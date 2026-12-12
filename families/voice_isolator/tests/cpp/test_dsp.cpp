/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/voice_isolator/runtime/dsp.h"

#include <cassert>
#include <cmath>
#include <complex>
#include <limits>
#include <stdexcept>
#include <vector>

int main() {
    constexpr double pi = 3.14159265358979323846;
    for (int length : {1, 7, 8, 9, 16, 17, 31, 64}) {
        std::vector<float> audio(length);
        for (int i = 0; i < length; ++i)
            audio[i] = static_cast<float>(0.2 * std::sin(i * 1.13) + 0.03 * std::cos(i * .37));
        const auto spectrum = trtmc::voice_isolator::stft(audio.data(), length, 16, 4);
        const int frames = length / 4 + 1;
        assert(spectrum.size() == static_cast<std::size_t>(9 * frames * 2));
        for (int f = 0; f < 9; ++f)
            for (int t = 0; t < frames; ++t) {
                std::complex<double> expected{};
                for (int j = 0; j < 16; ++j) {
                    int at = t * 4 + j - 8;
                    if (length > 8) {
                        if (at < 0)
                            at = -at;
                        if (at >= length)
                            at = 2 * length - 2 - at;
                    }
                    const float sample = at < 0 || at >= length ? 0.0F : audio[at];
                    const float window = static_cast<float>(0.5 - 0.5 * std::cos(2 * pi * j / 16));
                    expected += static_cast<double>(sample * window) *
                                std::polar(1.0, -2 * pi * f * j / 16);
                }
                const int at = (f * frames + t) * 2;
                assert(std::abs(expected - std::complex<double>(spectrum[at], spectrum[at + 1])) <
                       1e-6);
            }
        const auto reconstructed = trtmc::voice_isolator::istft(spectrum, length, 16, 4);
        for (int i = 0; i < length; ++i)
            assert(std::abs(reconstructed[i] - audio[i]) < 1e-6F);
        const std::vector<float> raw(static_cast<std::size_t>(9 * frames * 4), 0.0F);
        const auto identity =
            trtmc::voice_isolator::render(audio.data(), length, spectrum, raw, 16, 4);
        for (int i = 0; i < length; ++i)
            assert(identity[i] == audio[i]);
    }
    for (int n : {0, -1}) {
        bool rejected = false;
        try {
            trtmc::voice_isolator::stft(nullptr, n, 16, 4);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        assert(rejected);
    }
}
