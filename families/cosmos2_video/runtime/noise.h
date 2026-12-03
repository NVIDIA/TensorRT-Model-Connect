/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <cstdint>
#include <random>
#include <vector>

namespace trtmc::cosmos2_video {
// The family defines its seed stream; reference tests replay these exact operands
// instead of assuming that C++ and PyTorch seed implementations are identical.
inline std::vector<float> gaussian(std::uint32_t seed, std::size_t count) {
    std::mt19937 generator(seed);
    std::normal_distribution<float> normal;
    std::vector<float> values(count);
    for (auto& value : values)
        value = normal(generator);
    return values;
}
} // namespace trtmc::cosmos2_video
