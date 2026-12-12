/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace trtmc::ernie4_5_vl_moe {

using Position = std::array<int32_t, 3>;

inline constexpr int32_t kPositionLimit = 131072;

inline bool generation_fits(int64_t remaining_slots, int32_t next_position, int64_t count) {
    return count <= remaining_slots && count - 1 <= kPositionLimit - next_position;
}

inline int32_t greedy_token(const std::vector<float>& logits, std::size_t vocabulary) {
    if (vocabulary == 0 || vocabulary > logits.size())
        throw std::invalid_argument("Invalid ERNIE VL vocabulary size");
    const auto end = logits.begin() + vocabulary;
    if (!std::all_of(logits.begin(), end, [](float value) { return std::isfinite(value); }))
        throw std::runtime_error("ERNIE VL decoder produced non-finite logits");
    return static_cast<int32_t>(std::max_element(logits.begin(), end) - logits.begin());
}

struct MediaPositions {
    std::vector<Position> tokens;
    int32_t next;
};

inline MediaPositions media_positions(int32_t frames, int32_t patch_rows, int32_t patch_columns,
                                      int32_t start) {
    if (frames < 1 || (frames != 1 && frames % 2 != 0) || patch_rows < 2 || patch_rows % 2 != 0 ||
        patch_columns < 2 || patch_columns % 2 != 0)
        throw std::invalid_argument("Invalid ERNIE vision grid");

    const int32_t time = std::max(frames / 2, 1);
    const int32_t rows = patch_rows / 2;
    const int32_t columns = patch_columns / 2;
    const int32_t extent = std::max({time, rows, columns});
    if (start < 0 || extent > kPositionLimit || start > kPositionLimit - extent)
        throw std::invalid_argument("ERNIE vision grid exceeds the position limit");

    const int64_t count = int64_t{time} * rows * columns;
    if (count > kPositionLimit)
        throw std::invalid_argument("ERNIE vision grid exceeds the token limit");

    MediaPositions result{{}, start + extent};
    result.tokens.reserve(static_cast<std::size_t>(count));
    for (int32_t t = 0; t < time; ++t)
        for (int32_t h = 0; h < rows; ++h)
            for (int32_t w = 0; w < columns; ++w)
                result.tokens.push_back({start + t, start + h, start + w});
    return result;
}

inline std::array<float, 64> rotary_phases(const Position& position, float theta) {
    if (!std::isfinite(theta) || theta <= 1.0F ||
        std::any_of(position.begin(), position.end(),
                    [](int32_t value) { return value < 0 || value >= kPositionLimit; }))
        throw std::invalid_argument("Invalid ERNIE rotary parameters");

    std::array<float, 64> phases{};
    for (std::size_t i = 0; i < phases.size(); ++i) {
        // The final 20 frequencies use time. The others alternate height and width.
        const auto axis = i < 44 ? 1 + i % 2 : 0;
        const float exponent = static_cast<float>(i) / static_cast<float>(phases.size());
        phases[i] = static_cast<float>(position[axis]) / std::pow(theta, exponent);
    }
    return phases;
}

} // namespace trtmc::ernie4_5_vl_moe
