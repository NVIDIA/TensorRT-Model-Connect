/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "positions.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace trtmc::qwen4_moe {

Positions prompt_positions(const std::vector<std::uint8_t>& types, const std::vector<Grid>& images,
                           const std::vector<Grid>& videos, std::int32_t merge,
                           std::int32_t capacity) {
    if (types.empty() || capacity <= 0 || types.size() > static_cast<std::size_t>(capacity) ||
        merge <= 0)
        throw std::invalid_argument("Invalid Qwen4-MoE prompt length, capacity, or spatial merge");
    Positions result{{}, 0};
    result.prompt.reserve(types.size());
    std::size_t image_idx = 0;
    std::size_t video_idx = 0;
    std::int32_t tubelet = 0;

    for (std::size_t i = 0; i < types.size();) {
        if (types[i] == 0) {
            const auto pos = result.next++;
            result.prompt.push_back({pos, pos, pos});
            ++i;
            continue;
        }
        const auto kind = types[i];
        std::size_t end = i + 1;
        while (end < types.size() && types[end] == kind)
            ++end;
        if (kind != 1 && kind != 2)
            throw std::invalid_argument("Invalid Qwen4-MoE modality token type");
        const auto& grids = kind == 1 ? images : videos;
        const std::size_t idx = kind == 1 ? image_idx : video_idx;
        if (idx >= grids.size())
            throw std::invalid_argument("Qwen4-MoE media tokens lack a matching grid");
        const auto [t, h, w] = grids[idx];
        if (t <= 0 || h <= 0 || w <= 0 || h % merge != 0 || w % merge != 0 || (kind == 1 && t != 1))
            throw std::invalid_argument("Invalid Qwen4-MoE media patch grid");
        const std::int32_t height = h / merge;
        const std::int32_t width = w / merge;
        if (static_cast<std::int64_t>(height) * width != static_cast<std::int64_t>(end - i))
            throw std::invalid_argument("Qwen4-MoE media token span disagrees with grid");
        const std::int32_t start = result.next;
        for (std::int32_t y = 0; y < height; ++y) {
            for (std::int32_t x = 0; x < width; ++x)
                result.prompt.push_back({start, start + y, start + x});
        }
        result.next += std::max(height, width);
        if (kind == 1) {
            ++image_idx;
        } else if (++tubelet == t) {
            ++video_idx;
            tubelet = 0;
        }
        i = end;
    }
    if (image_idx != images.size() || video_idx != videos.size() || tubelet != 0)
        throw std::invalid_argument("Unconsumed Qwen4-MoE image or video grids");
    return result;
}

std::vector<float> rotary_row(Position position, float theta,
                              const std::array<std::int32_t, 3>& mrope_section) {
    if (!std::isfinite(theta) || theta <= 0.0F ||
        *std::min_element(position.begin(), position.end()) < 0)
        throw std::invalid_argument("Invalid Qwen4-MoE rotary parameters");
    if (mrope_section[0] <= 0 || mrope_section[1] <= 0 || mrope_section[2] <= 0)
        throw std::invalid_argument("Qwen4-MoE mrope_section entries must be positive");
    const std::int32_t half_rot = mrope_section[0] + mrope_section[1] + mrope_section[2];
    const std::int32_t h_limit = mrope_section[1] * 3;
    const std::int32_t w_limit = mrope_section[2] * 3;
    std::vector<float> row(static_cast<std::size_t>(half_rot) * 2U);
    for (std::int32_t k = 0; k < half_rot; ++k) {
        int axis = 0;
        if (k % 3 == 1 && k < h_limit)
            axis = 1;
        else if (k % 3 == 2 && k < w_limit)
            axis = 2;
        const double inv_freq =
            1.0 / std::pow(static_cast<double>(theta),
                           static_cast<double>(k) / static_cast<double>(half_rot));
        const float phase = static_cast<float>(static_cast<double>(position[axis]) * inv_freq);
        row[static_cast<std::size_t>(k)] = std::cos(phase);
        row[static_cast<std::size_t>(k + half_rot)] = std::sin(phase);
    }
    return row;
}

} // namespace trtmc::qwen4_moe
