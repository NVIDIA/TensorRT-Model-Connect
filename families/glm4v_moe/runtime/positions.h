/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace trtmc::glm4v_moe {
inline constexpr std::int32_t kImageTokenId = 151363;
struct Positions {
    std::vector<std::int32_t> image_indices, coordinates;
};
inline Positions image_positions(const std::vector<std::int32_t>& ids, int capacity) {
    if (ids.size() > static_cast<std::size_t>(capacity))
        throw std::invalid_argument("glm4v_moe prompt exceeds position capacity");
    Positions result{std::vector<std::int32_t>(capacity), std::vector<std::int32_t>(3 * capacity)};
    int position = 0, images = 0;
    for (std::size_t i = 0; i < ids.size();) {
        if (ids[i] == kImageTokenId) {
            if (++images != 1 || i + 64 > ids.size())
                throw std::invalid_argument("glm4v_moe requires one complete image block");
            for (int j = 0; j < 64; ++j) {
                if (ids[i + j] != kImageTokenId)
                    throw std::invalid_argument("glm4v_moe image placeholders must be contiguous");
                result.image_indices[i + j] = j;
                result.coordinates[i + j] = position;
                result.coordinates[capacity + i + j] = position + j / 8;
                result.coordinates[2 * capacity + i + j] = position + j % 8;
            }
            position += 8;
            i += 64;
        } else {
            for (int axis = 0; axis < 3; ++axis)
                result.coordinates[axis * capacity + i] = position;
            ++position;
            ++i;
        }
    }
    if (images != 1)
        throw std::invalid_argument("glm4v_moe requires one image block");
    return result;
}
} // namespace trtmc::glm4v_moe
