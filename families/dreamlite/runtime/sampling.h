/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>
namespace trtmc::dreamlite {
inline std::vector<float> initial_noise(uint32_t seed) {
    std::mt19937 generator(seed);
    std::vector<float> data(4 * 64 * 64);
    for (auto& value : data)
        value = static_cast<float>(generator() & 0xffffffu) * (1.F / 16777216.F);
    for (size_t i = 0; i < data.size(); i += 16)
        for (size_t j = 0; j < 8; ++j) {
            const float radius = std::sqrt(-2.F * std::log(1.F - data[i + j]));
            const float theta = 6.2831853071795864769F * data[i + j + 8];
            data[i + j] = radius * std::cos(theta);
            data[i + j + 8] = radius * std::sin(theta);
        }
    return data;
}
} // namespace trtmc::dreamlite
