/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/voice_isolator/runtime/dsp.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <stdexcept>

namespace trtmc::voice_isolator {
namespace {
constexpr double pi = 3.14159265358979323846;
void geometry(int samples, int n_fft, int hop) {
    if (samples < 1 || samples > 384000 || n_fft < 4 || n_fft > 2048 ||
        (n_fft & (n_fft - 1)) != 0 || hop < 1 || hop > n_fft / 2)
        throw std::invalid_argument("voice_isolator invalid DSP geometry");
}
std::vector<float> window(int n_fft) {
    std::vector<float> out(n_fft);
    for (int i = 0; i < n_fft; ++i)
        out[i] = static_cast<float>(0.5 - 0.5 * std::cos(2 * pi * i / n_fft));
    return out;
}
void fft(std::vector<std::complex<double>>& values, bool inverse) {
    const std::size_t n = values.size();
    for (std::size_t i = 1, j = 0; i < n; ++i) {
        std::size_t bit = n >> 1;
        for (; j & bit; bit >>= 1)
            j ^= bit;
        j ^= bit;
        if (i < j)
            std::swap(values[i], values[j]);
    }
    for (std::size_t length = 2; length <= n; length <<= 1) {
        const auto step = std::polar(1.0, (inverse ? 2 : -2) * pi / length);
        for (std::size_t i = 0; i < n; i += length) {
            std::complex<double> phase{1.0, 0.0};
            for (std::size_t j = 0; j < length / 2; ++j) {
                const auto a = values[i + j], b = values[i + j + length / 2] * phase;
                values[i + j] = a + b;
                values[i + j + length / 2] = a - b;
                phase *= step;
            }
        }
    }
    if (inverse)
        for (auto& value : values)
            value /= static_cast<double>(n);
}
} // namespace

std::vector<float> stft(const float* audio, int samples, int n_fft, int hop) {
    geometry(samples, n_fft, hop);
    if (!audio)
        throw std::invalid_argument("voice_isolator null PCM");
    const int frames = samples / hop + 1, bins = n_fft / 2 + 1;
    const auto hann = window(n_fft);
    std::vector<float> out(static_cast<std::size_t>(bins) * frames * 2);
    std::vector<std::complex<double>> frame(n_fft);
    for (int t = 0; t < frames; ++t) {
        for (int j = 0; j < n_fft; ++j) {
            int at = t * hop + j - n_fft / 2;
            if (samples > n_fft / 2) {
                if (at < 0)
                    at = -at;
                if (at >= samples)
                    at = 2 * samples - 2 - at;
            }
            const float sample = at < 0 || at >= samples ? 0.0F : audio[at];
            frame[j] = static_cast<double>(sample * hann[j]);
        }
        fft(frame, false);
        for (int f = 0; f < bins; ++f) {
            const std::size_t at = (static_cast<std::size_t>(f) * frames + t) * 2;
            out[at] = static_cast<float>(frame[f].real());
            out[at + 1] = static_cast<float>(frame[f].imag());
        }
    }
    return out;
}

std::vector<float> istft(const std::vector<float>& spectrum, int samples, int n_fft, int hop) {
    geometry(samples, n_fft, hop);
    const int frames = samples / hop + 1, bins = n_fft / 2 + 1;
    if (spectrum.size() != static_cast<std::size_t>(bins) * frames * 2)
        throw std::invalid_argument("voice_isolator invalid spectrum shape");
    const int total = (frames - 1) * hop + n_fft;
    const auto hann = window(n_fft);
    std::vector<double> sum(total), norm(total);
    std::vector<std::complex<double>> frame(n_fft);
    for (int t = 0; t < frames; ++t) {
        for (int f = 0; f < bins; ++f) {
            const std::size_t at = (static_cast<std::size_t>(f) * frames + t) * 2;
            frame[f] = {spectrum[at], spectrum[at + 1]};
        }
        for (int f = bins; f < n_fft; ++f)
            frame[f] = std::conj(frame[n_fft - f]);
        fft(frame, true);
        for (int j = 0; j < n_fft; ++j) {
            sum[t * hop + j] += frame[j].real() * hann[j];
            norm[t * hop + j] += static_cast<double>(hann[j]) * hann[j];
        }
    }
    std::vector<float> out(samples);
    for (int i = 0; i < samples; ++i) {
        const int at = i + n_fft / 2;
        if (at >= total || norm[at] <= 1e-11)
            throw std::invalid_argument("voice_isolator unsupported overlap envelope");
        out[i] = static_cast<float>(sum[at] / norm[at]);
    }
    return out;
}

std::vector<float> render(const float* audio, int samples, const std::vector<float>& spectrum,
                          const std::vector<float>& raw, int n_fft, int hop) {
    geometry(samples, n_fft, hop);
    const std::size_t count = static_cast<std::size_t>(n_fft / 2 + 1) * (samples / hop + 1);
    if (!audio || spectrum.size() != count * 2 || raw.size() != count * 4)
        throw std::invalid_argument("voice_isolator invalid correction inputs");
    std::vector<float> correction(count * 2);
    for (std::size_t i = 0; i < count; ++i) {
        const std::complex<float> value{spectrum[2 * i], spectrum[2 * i + 1]};
        const std::complex<float> mask{2 * std::tanh(raw[4 * i]), 2 * std::tanh(raw[4 * i + 1])};
        const float r = std::tanh(raw[4 * i + 2]), s = std::tanh(raw[4 * i + 3]);
        const float scale = 0.5F * std::abs(value) / std::max(1.0F, std::hypot(r, s));
        const auto result = value * mask + std::complex<float>{r * scale, s * scale};
        correction[2 * i] = result.real();
        correction[2 * i + 1] = result.imag();
    }
    auto out = istft(correction, samples, n_fft, hop);
    for (int i = 0; i < samples; ++i)
        out[i] += audio[i];
    return out;
}
} // namespace trtmc::voice_isolator
