/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/voxtral_realtime/runtime/frontend.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace trtmc::voxtral_realtime {
namespace {

constexpr double kPi = 3.14159265358979323846;

std::size_t smallest_factor(std::size_t size) {
    for (std::size_t factor : {2U, 3U, 5U}) {
        if (size % factor == 0)
            return factor;
    }
    return size;
}

// Nonzero bin range of every mel filter; a Slaney bank overlaps only neighbours.
struct SparseFilters {
    std::vector<std::int32_t> first, last;
};

SparseFilters sparse_filters(const std::vector<float>& filters, std::int32_t bins,
                             std::int32_t mels) {
    SparseFilters sparse{std::vector<std::int32_t>(static_cast<std::size_t>(mels), 0),
                         std::vector<std::int32_t>(static_cast<std::size_t>(mels), -1)};
    for (std::int32_t mel = 0; mel < mels; ++mel) {
        for (std::int32_t bin = 0; bin < bins; ++bin) {
            if (filters[static_cast<std::size_t>(bin) * mels + mel] == 0.0F)
                continue;
            if (sparse.last[mel] < 0)
                sparse.first[mel] = bin;
            sparse.last[mel] = bin;
        }
    }
    return sparse;
}

} // namespace

Fft::Fft(std::int32_t length) : length_(length) {
    if (length <= 0)
        throw std::invalid_argument("FFT length must be positive");
    auto remainder = static_cast<std::size_t>(length);
    for (std::size_t factor : {2U, 3U, 5U}) {
        while (remainder % factor == 0)
            remainder /= factor;
    }
    if (remainder != 1)
        throw std::invalid_argument("FFT length must factor into 2, 3 and 5");
    twiddles_.resize(static_cast<std::size_t>(length));
    for (std::size_t index = 0; index < twiddles_.size(); ++index)
        twiddles_[index] = std::polar(1.0, -2.0 * kPi * static_cast<double>(index) / length);
    scratch_.resize(static_cast<std::size_t>(length));
}

void Fft::forward(const std::complex<double>* input, std::complex<double>* output) {
    transform(input, 1, static_cast<std::size_t>(length_), output);
}

// Decimation in time: the `factor` interleaved subsequences are transformed into
// consecutive blocks of `output` and then combined with the twiddle factors.
void Fft::transform(const std::complex<double>* input, std::size_t stride, std::size_t size,
                    std::complex<double>* output) {
    if (size == 1) {
        output[0] = input[0];
        return;
    }
    const std::size_t factor = smallest_factor(size);
    const std::size_t block = size / factor;
    for (std::size_t r = 0; r < factor; ++r)
        transform(input + r * stride, stride * factor, block, output + r * block);
    const auto length = static_cast<std::size_t>(length_);
    const std::size_t step = length / size;
    std::complex<double> rotated[5];
    for (std::size_t k = 0; k < block; ++k) {
        for (std::size_t r = 0; r < factor; ++r)
            rotated[r] = output[r * block + k] * twiddles_[(r * k * step) % length];
        for (std::size_t q = 0; q < factor; ++q) {
            std::complex<double> sum = 0.0;
            for (std::size_t r = 0; r < factor; ++r)
                sum += rotated[r] * twiddles_[(r * q * block * step) % length];
            scratch_[q * block + k] = sum;
        }
    }
    std::copy(scratch_.begin(), scratch_.begin() + static_cast<std::ptrdiff_t>(size), output);
}

std::vector<float> downmix(const float* samples, std::size_t count, std::uint32_t channels) {
    if (samples == nullptr || count == 0)
        throw std::invalid_argument("Voxtral Realtime requires nonempty PCM audio");
    if (channels == 0 || count % channels != 0)
        throw std::invalid_argument(
            "Voxtral Realtime PCM must hold whole frames of a positive channel count");
    if (!std::all_of(samples, samples + count, [](float value) { return std::isfinite(value); }))
        throw std::invalid_argument("Voxtral Realtime PCM samples must be finite");
    if (channels == 1)
        return {samples, samples + count};
    std::vector<float> mono(count / channels);
    for (std::size_t frame = 0; frame < mono.size(); ++frame) {
        double sum = 0.0;
        for (std::uint32_t channel = 0; channel < channels; ++channel)
            sum += samples[frame * channels + channel];
        mono[frame] = static_cast<float>(sum / channels);
    }
    return mono;
}

std::vector<float> log_mel_features(const std::vector<float>& pcm,
                                    const std::vector<float>& filters, int32_t n_fft, int32_t hop,
                                    int32_t mels, float floor, int32_t capacity_frames) {
    const int32_t bins = n_fft / 2 + 1;
    if (n_fft <= 0 || n_fft % 2 || hop <= 0 || mels <= 0 || capacity_frames <= 0 ||
        filters.size() != static_cast<std::size_t>(bins) * mels ||
        pcm.size() <= static_cast<std::size_t>(n_fft / 2) || pcm.size() % hop ||
        pcm.size() / hop > static_cast<std::size_t>(capacity_frames))
        throw std::invalid_argument("Voxtral Realtime STFT geometry is inconsistent");
    if (!std::isfinite(floor) || !std::all_of(filters.begin(), filters.end(),
                                              [](float x) { return std::isfinite(x) && x >= 0; }))
        throw std::invalid_argument("Voxtral Realtime mel filter bank is invalid");
    const auto sparse = sparse_filters(filters, bins, mels);
    const auto length = static_cast<std::int64_t>(pcm.size());
    const auto frames = length / hop;
    std::vector<float> output(static_cast<std::size_t>(mels) * capacity_frames, (floor + 4) / 4);
    std::vector<double> window(n_fft), power(bins);
    for (int32_t sample = 0; sample < n_fft; ++sample)
        window[sample] = 0.5 - 0.5 * std::cos(2 * kPi * sample / n_fft);
    std::vector<std::complex<double>> input(n_fft), spectrum(n_fft);
    Fft fft(n_fft);
    for (std::int64_t frame = 0; frame < frames; ++frame) {
        const auto start = frame * hop - n_fft / 2;
        for (int32_t sample = 0; sample < n_fft; ++sample) {
            auto index = start + sample;
            if (index < 0)
                index = -index;
            else if (index >= length)
                index = 2 * (length - 1) - index;
            input[sample] = {pcm[index] * window[sample], 0.0};
        }
        fft.forward(input.data(), spectrum.data());
        for (int32_t bin = 0; bin < bins; ++bin)
            power[bin] = std::norm(spectrum[bin]);
        for (int32_t mel = 0; mel < mels; ++mel) {
            double energy = 0;
            for (int32_t bin = sparse.first[mel]; bin <= sparse.last[mel]; ++bin)
                energy += filters[static_cast<std::size_t>(bin) * mels + mel] * power[bin];
            const auto log = std::log10(std::max(energy, 1e-10));
            output[static_cast<std::size_t>(mel) * capacity_frames + frame] =
                static_cast<float>((std::max(log, static_cast<double>(floor)) + 4) / 4);
        }
    }
    return output;
}

} // namespace trtmc::voxtral_realtime
