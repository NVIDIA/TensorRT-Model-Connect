/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <array>
#include <cstdint>
#include <utility>
#include <vector>

namespace trtmc::poolformer {

struct PreprocessConfig {
    std::int32_t image_size{0};
    std::int32_t resize_shortest_edge{0};
    std::array<float, 3> image_mean{0.0F, 0.0F, 0.0F};
    std::array<float, 3> image_std{1.0F, 1.0F, 1.0F};
};

void validate_preprocess_config(const PreprocessConfig& config);

std::pair<std::int32_t, std::int32_t> resized_dimensions(std::int32_t image_height,
                                                         std::int32_t image_width,
                                                         std::int32_t resize_shortest_edge);

std::vector<float> preprocess_image_f32(const float* image_pixels, std::int32_t image_height,
                                        std::int32_t image_width, const PreprocessConfig& config);

std::vector<float> preprocess_image_u8(const std::uint8_t* image_pixels, std::int32_t image_height,
                                       std::int32_t image_width, const PreprocessConfig& config);

} // namespace trtmc::poolformer
