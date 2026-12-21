/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/audioflamingo3/runtime/audio_frontend.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <stdexcept>
#include <string>

namespace trtmc::audioflamingo3 {
namespace {

using Complex = std::complex<double>;
constexpr double kPi = 3.14159265358979323846;

// Recursive mixed-radix decimation-in-time DFT in double precision for lengths with small prime
// factors (the window length 400 = 2^4 * 5^2).
class Fft {
  public:
    explicit Fft(int32_t n) : n_(n) {
        if (n <= 0)
            throw std::invalid_argument("Audio Flamingo 3 FFT length must be positive");
        int32_t rest = n;
        for (const int32_t radix : {5, 3, 2}) {
            while (rest % radix == 0) {
                factors_.push_back(radix);
                rest /= radix;
            }
        }
        if (rest != 1)
            throw std::invalid_argument("Audio Flamingo 3 FFT length must factor into 2, 3 and 5");
        twiddles_.resize(static_cast<std::size_t>(n));
        for (int32_t k = 0; k < n; ++k)
            twiddles_[static_cast<std::size_t>(k)] = std::polar(1.0, -2.0 * kPi * k / n);
    }

    void forward(const Complex* input, Complex* output) const { run(input, output, n_, 1, 0); }

  private:
    void run(const Complex* input, Complex* output, int32_t n, int32_t stride,
             std::size_t level) const {
        if (n == 1) {
            output[0] = input[0];
            return;
        }
        const int32_t radix = factors_[level];
        const int32_t m = n / radix;
        for (int32_t r = 0; r < radix; ++r)
            run(input + static_cast<std::ptrdiff_t>(r) * stride,
                output + static_cast<std::ptrdiff_t>(r) * m, m, stride * radix, level + 1);
        const int32_t step = n_ / n; // w_n^j = w_N^(j * N / n)
        Complex sub[5];
        for (int32_t k = 0; k < m; ++k) {
            for (int32_t r = 0; r < radix; ++r)
                sub[r] = output[r * m + k];
            for (int32_t q = 0; q < radix; ++q) {
                const int32_t bin = k + q * m;
                Complex sum = sub[0];
                for (int32_t r = 1; r < radix; ++r)
                    sum += sub[r] * twiddles_[static_cast<std::size_t>((r * bin) % n * step)];
                output[bin] = sum;
            }
        }
    }

    int32_t n_;
    std::vector<int32_t> factors_;
    std::vector<Complex> twiddles_;
};

// torch.hann_window(n) (periodic): 0.5 - 0.5 cos(2 pi i / n), as float32 values.
std::vector<double> hann_window(int32_t n) {
    std::vector<double> window(static_cast<std::size_t>(n));
    for (int32_t i = 0; i < n; ++i)
        window[static_cast<std::size_t>(i)] =
            static_cast<float>(0.5 - 0.5 * std::cos(2.0 * kPi * i / static_cast<double>(n)));
    return window;
}

} // namespace

void AudioFrontendConfig::validate() const {
    const auto bins = static_cast<std::size_t>(n_fft / 2 + 1);
    if (sampling_rate <= 0 || n_fft <= 0 || hop_length <= 0 || num_mel_bins <= 0 ||
        window_samples <= 0 || window_frames <= 0 || max_windows <= 0 ||
        window_samples % hop_length != 0 || window_frames != window_samples / hop_length ||
        n_fft / 2 >= window_samples ||
        mel_filters.size() != bins * static_cast<std::size_t>(num_mel_bins))
        throw std::runtime_error("Audio Flamingo 3 audio front-end settings are inconsistent");
}

std::vector<WindowSpan> split_windows(std::size_t sample_count, const AudioFrontendConfig& config) {
    const auto window = static_cast<std::size_t>(config.window_samples);
    const std::size_t count =
        std::min<std::size_t>(sample_count == 0 ? 1 : (sample_count - 1) / window + 1,
                              static_cast<std::size_t>(config.max_windows));
    std::vector<WindowSpan> spans;
    for (std::size_t i = 0; i < count; ++i) {
        const std::size_t begin = std::min(i * window, sample_count);
        const std::size_t end = std::min((i + 1) * window, sample_count);
        spans.push_back({begin, static_cast<int32_t>(end - begin)});
    }
    return spans;
}

int32_t valid_frames(int32_t length, const AudioFrontendConfig& config) {
    return (std::max(length, 0) + config.hop_length - 1) / config.hop_length;
}

int32_t audio_rows(int32_t frames) {
    return frames <= 0 ? 0 : ((frames - 1) / 2 + 1) / 2;
}

namespace detail {

std::vector<double> rfft_power(const std::vector<double>& frame) {
    const auto n = static_cast<int32_t>(frame.size());
    const Fft fft(n);
    std::vector<Complex> input(frame.begin(), frame.end());
    std::vector<Complex> output(frame.size());
    fft.forward(input.data(), output.data());
    std::vector<double> power(static_cast<std::size_t>(n / 2 + 1));
    for (std::size_t k = 0; k < power.size(); ++k)
        power[k] = std::norm(output[k]);
    return power;
}

} // namespace detail

std::vector<float> log_mel(const float* samples, int32_t length,
                           const AudioFrontendConfig& config) {
    config.validate();
    if (length < 0 || length > config.window_samples || (length > 0 && samples == nullptr))
        throw std::invalid_argument("Audio Flamingo 3 audio window is out of range");
    const int32_t n = config.window_samples;
    const int32_t half = config.n_fft / 2;
    const int32_t bins = config.n_fft / 2 + 1;
    const int32_t mels = config.num_mel_bins;
    const int32_t frames = config.window_frames;
    // The window zero-padded to its full length, then reflect-padded by n_fft / 2 on both sides
    // (torch.stft).
    const auto sample = [&](int32_t index) -> double {
        return index < length ? samples[index] : 0.0;
    };
    const auto padded = [&](int32_t index) -> double {
        const int32_t i = index - half;
        if (i < 0)
            return sample(-i);
        if (i >= n)
            return sample(2 * (n - 1) - i);
        return sample(i);
    };
    const auto window = hann_window(config.n_fft);
    const Fft fft(config.n_fft);
    std::vector<Complex> frame(static_cast<std::size_t>(config.n_fft));
    std::vector<Complex> spectrum(static_cast<std::size_t>(config.n_fft));
    std::vector<float> features(static_cast<std::size_t>(mels) * frames);
    std::vector<double> mel(static_cast<std::size_t>(mels));
    for (int32_t t = 0; t < frames; ++t) {
        bool silent = true;
        for (int32_t i = 0; i < config.n_fft; ++i) {
            const double value = padded(t * config.hop_length + i);
            silent = silent && value == 0.0;
            frame[static_cast<std::size_t>(i)] = value * window[static_cast<std::size_t>(i)];
        }
        std::fill(mel.begin(), mel.end(), 0.0);
        if (!silent) {
            fft.forward(frame.data(), spectrum.data());
            for (int32_t f = 0; f < bins; ++f) {
                const double power = std::norm(spectrum[static_cast<std::size_t>(f)]);
                const float* row = config.mel_filters.data() + static_cast<std::size_t>(f) * mels;
                for (int32_t m = 0; m < mels; ++m)
                    mel[static_cast<std::size_t>(m)] += power * row[m];
            }
        }
        for (int32_t m = 0; m < mels; ++m)
            features[static_cast<std::size_t>(m) * frames + t] =
                std::log10(std::max(static_cast<float>(mel[static_cast<std::size_t>(m)]), 1e-10F));
    }
    const float floor = *std::max_element(features.begin(), features.end()) - 8.0F;
    for (auto& value : features)
        value = (std::max(value, floor) + 4.0F) / 4.0F;
    return features;
}

} // namespace trtmc::audioflamingo3
