/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "trtmc/internal/image.h"

#include <cstdint>
#include <vector>

namespace trtmc::exaone4_5 {

struct ImageConfig {
    int patch;
    int temporal;
    int merge;
    int window;
    int head_dim;
    int min_pixels;
    int max_pixels;

    int patch_values() const { return 3 * temporal * patch * patch; }
};

struct Grid {
    int height;
    int width;
    int rows() const { return height * width; }
};

struct VisionInput {
    std::vector<std::uint16_t> patches;
    std::vector<float> cos;
    std::vector<float> sin;
    std::vector<std::int32_t> window_ids;
};

Grid image_grid(const internal::ImageView& image, const ImageConfig& config);
VisionInput preprocess_image(const internal::ImageView& image, const Grid& grid,
                             const ImageConfig& config);

} // namespace trtmc::exaone4_5
