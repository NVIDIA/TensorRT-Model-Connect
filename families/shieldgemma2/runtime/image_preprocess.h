/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "trtmc/internal/image.h"

#include <array>
#include <cstdint>
#include <vector>

namespace trtmc::shieldgemma2 {

struct PreprocessConfig {
    std::int32_t image_height{896};
    std::int32_t image_width{896};
    std::int32_t resample{2};
    float rescale_factor{1.0F / 255.0F};
    std::array<float, 3> image_mean{0.5F, 0.5F, 0.5F};
    std::array<float, 3> image_std{0.5F, 0.5F, 0.5F};
};

struct Rgb8Image {
    std::vector<std::uint8_t> pixels;
    std::int32_t height{0};
    std::int32_t width{0};
};

void validate_preprocess_config(const PreprocessConfig& config);

Rgb8Image image_view_to_rgb8(const internal::ImageView& image);

std::vector<std::uint8_t> resize_bilinear_aa(const std::vector<std::uint8_t>& rgb,
                                             std::int32_t height, std::int32_t width,
                                             std::int32_t out_height, std::int32_t out_width);

std::vector<float> preprocess_image(const internal::ImageView& image,
                                    const PreprocessConfig& config);

} // namespace trtmc::shieldgemma2
