/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <array>
#include <cstdint>
#include <vector>

namespace trtmc::qwen4_moe {

using Position = std::array<std::int32_t, 3>;

struct Grid {
    std::int32_t t{0};
    std::int32_t h{0};
    std::int32_t w{0};
};

struct Positions {
    std::vector<Position> prompt;
    std::int32_t next{0};
};

Positions prompt_positions(const std::vector<std::uint8_t>& types, const std::vector<Grid>& images,
                           const std::vector<Grid>& videos, std::int32_t merge,
                           std::int32_t capacity);

std::vector<float> rotary_row(Position position, float theta,
                              const std::array<std::int32_t, 3>& mrope_section);

} // namespace trtmc::qwen4_moe
