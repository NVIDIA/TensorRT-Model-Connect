/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>
namespace trtmc::longcat_audio_dit {
inline std::vector<float> initial_noise(uint64_t seed, size_t count) {
    auto next = [&]() {
        uint64_t z = (seed += UINT64_C(0x9e3779b97f4a7c15));
        z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
        return z ^ (z >> 31);
    };
    auto uniform = [&]() { return (static_cast<double>(next() >> 11) + .5) * 0x1.0p-53; };
    std::vector<float> result(count);
    for (auto& value : result) {
        const double u = uniform(), v = uniform();
        value =
            static_cast<float>(std::sqrt(-2 * std::log(u)) * std::cos(6.28318530717958647692 * v));
    }
    return result;
}
inline std::string normalize_prompt(const std::string& text) {
    std::string result;
    bool space = false;
    for (unsigned char byte : text) {
        if (byte > 127)
            throw std::invalid_argument("longcat_audio_dit currently accepts ASCII prompts");
        const bool blank = byte == '"' || (byte >= 9 && byte <= 13) || (byte >= 28 && byte <= 32);
        if (blank) {
            space = !result.empty();
            continue;
        }
        if (space) {
            result.push_back(' ');
            space = false;
        }
        result.push_back(byte >= 'A' && byte <= 'Z' ? static_cast<char>(byte - 'A' + 'a')
                                                    : static_cast<char>(byte));
    }
    return result;
}
} // namespace trtmc::longcat_audio_dit
