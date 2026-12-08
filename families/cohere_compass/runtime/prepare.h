/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "trtmc/internal/image.h"

#include <array>
#include <cstdint>
#include <vector>

namespace trtmc::cohere_compass {

struct VisionConfig {
    int patch, temporal, merge, position_side, head_dim, min_pixels, max_pixels, max_patches;
};

struct VisionInput {
    int grid_h, grid_w;
    std::vector<float> patches, position_factors, cosines, sines;
    std::vector<std::int32_t> position_indices;
};

using Position = std::array<int, 3>;

VisionInput prepare_image(const internal::ImageView&, const VisionConfig&);
std::vector<Position> text_positions(int before, int height, int width, int after);
void text_rope(const std::vector<Position>&, const std::vector<int>& axes, float theta,
               std::vector<float>& cosines, std::vector<float>& sines);
std::vector<float> attention_mask(int length, int window);

} // namespace trtmc::cohere_compass
