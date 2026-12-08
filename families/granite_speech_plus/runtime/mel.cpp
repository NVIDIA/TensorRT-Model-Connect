/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/granite_speech_plus/runtime/mel.h"

#include "trtmc/internal/config.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <stdexcept>
namespace trtmc::granite_speech_plus {
namespace {
void fft_radix2_inplace(std::vector<std::complex<double>>& values) {
    const std::size_t n = values.size();
    for (std::size_t i = 1, j = 0; i < n; ++i) {
        std::size_t bit = n >> 1;
        for (; (j & bit) != 0; bit >>= 1)
            j ^= bit;
        j ^= bit;
        if (i < j)
            std::swap(values[i], values[j]);
    }
    for (std::size_t length = 2; length <= n; length <<= 1) {
        const double angle = -2.0 * M_PI / static_cast<double>(length);
        const std::complex<double> step(std::cos(angle), std::sin(angle));
        for (std::size_t start = 0; start < n; start += length) {
            std::complex<double> factor(1.0, 0.0);
            for (std::size_t offset = 0; offset < length / 2; ++offset) {
                const auto even = values[start + offset];
                const auto odd = values[start + offset + length / 2] * factor;
                values[start + offset] = even + odd;
                values[start + offset + length / 2] = even - odd;
                factor *= step;
            }
        }
    }
}

} // namespace
std::vector<float> mel_features(const float* samples, int count, const MelConfig& c) {
    if (c.window.size() != 400 || c.filters.size() != 80 * 257)
        throw std::invalid_argument("granite_speech_plus invalid mel coefficients");
    if (!samples || count != 66560)
        throw internal::ConfigError("granite_speech_plus requires exactly 66560 mono samples");
    if (!std::all_of(samples, samples + count,
                     [](float value) { return std::isfinite(value) && value >= -1 && value <= 1; }))
        throw internal::ConfigError("granite_speech_plus requires finite audio in [-1,1]");
    std::vector<float> values(417 * 80), power(257);
    std::vector<std::complex<double>> buffer(512);
    float maximum = -std::numeric_limits<float>::infinity();
    for (int frame = 0; frame < 417; ++frame) {
        std::fill(buffer.begin(), buffer.end(), std::complex<double>{0, 0});
        for (int j = 0; j < 400; ++j) {
            int source = frame * 160 - 200 + j;
            if (source < 0)
                source = -source;
            if (source >= count)
                source = 2 * count - 2 - source;
            buffer[j + 56] = {static_cast<double>(samples[source] * c.window[j]), 0};
        }
        fft_radix2_inplace(buffer);
        for (int bin = 0; bin < 257; ++bin)
            power[bin] = static_cast<float>(std::norm(buffer[bin]));
        for (int mel = 0; mel < 80; ++mel) {
            double energy = 0;
            for (int bin = 0; bin < 257; ++bin)
                energy += static_cast<double>(power[bin]) * c.filters[mel * 257 + bin];
            const float value = std::log10(std::max(static_cast<float>(energy), 1e-10F));
            values[frame * 80 + mel] = value;
            maximum = std::max(maximum, value);
        }
    }
    // Clipping observes the entire spectrogram before the final odd frame is removed.
    values.resize(416 * 80);
    for (auto& value : values)
        value = std::max(value, maximum - 8.F) / 4.F + 1.F;
    // Adjacent 80-channel frames become one 160-channel encoder row.
    return values;
}
} // namespace trtmc::granite_speech_plus
