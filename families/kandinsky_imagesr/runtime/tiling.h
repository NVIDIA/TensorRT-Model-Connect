/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "trtmc/internal/image.h"

#include <cstdint>
#include <vector>

namespace trtmc::kandinsky_imagesr {

struct PaddedImage {
    std::vector<float> chw; // [3, padded_h, padded_w] in [0, 1]
    std::int32_t orig_h{0};
    std::int32_t orig_w{0};
    std::int32_t padded_h{0};
    std::int32_t padded_w{0};
};

struct TilePlan {
    std::int32_t orig_h{0};
    std::int32_t orig_w{0};
    std::int32_t padded_h{0};
    std::int32_t padded_w{0};
    std::int32_t out_h{0};
    std::int32_t out_w{0};
    std::vector<std::int32_t> tops;
    std::vector<std::int32_t> lefts;
};

TilePlan plan_tiling(const internal::ImageView& image, std::int32_t lq_tile,
                     std::int32_t upscale_factor, double overlap);

std::vector<std::int32_t> tile_positions(std::int32_t length, std::int32_t tile,
                                         std::int32_t stride);

std::vector<float> boundary_aware_window(std::int32_t height, std::int32_t width, bool top,
                                         bool bottom, bool left, bool right);

PaddedImage validate_and_pad_input(const internal::ImageView& image, std::int32_t min_tile);

std::vector<float> extract_and_upscale_tile(const PaddedImage& padded, std::int32_t top,
                                            std::int32_t left, std::int32_t lq_tile,
                                            std::int32_t hr_tile);

void accumulate_tile(const float* tile_chw, const float* window_hw, std::int32_t tile_size,
                     std::int32_t top_hr, std::int32_t left_hr, std::int32_t out_h,
                     std::int32_t out_w, std::vector<float>& accum_chw,
                     std::vector<float>& weight_hw);

ImageResult finalize_blended_image(const std::vector<float>& accum_chw,
                                   const std::vector<float>& weight_hw, std::int32_t out_h,
                                   std::int32_t out_w, std::int32_t crop_h, std::int32_t crop_w);

} // namespace trtmc::kandinsky_imagesr
