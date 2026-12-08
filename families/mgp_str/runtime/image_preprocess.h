/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "trtmc/internal/image.h"

#include <array>
#include <cstdint>
#include <vector>

namespace trtmc::mgp_str {

struct PreprocessConfig {
    std::int32_t height{32};
    std::int32_t width{128};
    std::int32_t resample{3}; // Pillow 13.0.0: 2 = bilinear, 3 = bicubic
    double rescale_factor{1.0 / 255.0};
    bool do_normalize{false};
    std::array<float, 3> image_mean{0.0F, 0.0F, 0.0F};
    std::array<float, 3> image_std{1.0F, 1.0F, 1.0F};
};

void validate_preprocess_config(const PreprocessConfig& config);

std::vector<std::uint8_t> to_rgb8(const internal::ImageView& image);

std::vector<std::uint8_t> resize_pillow(const std::uint8_t* rgb, std::int32_t height,
                                        std::int32_t width, std::int32_t output_height,
                                        std::int32_t output_width, std::int32_t resample);

std::vector<float> preprocess(const internal::ImageView& image, const PreprocessConfig& config);

} // namespace trtmc::mgp_str
