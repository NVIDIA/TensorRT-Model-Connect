/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace trtmc::ijepa {

struct PreprocessConfig {
    std::int32_t input_image_h{224};
    std::int32_t input_image_w{224};
    std::vector<float> image_mean{0.5F, 0.5F, 0.5F};
    std::vector<float> image_std{0.5F, 0.5F, 0.5F};
    double rescale_factor{1.0 / 255.0};
};

namespace detail {

struct TapRange {
    std::int32_t first{0};
    std::int32_t end{0};
};

double pillow_bilinear(double value);
TapRange pillow_tap_range(double center, double support, std::int32_t input_size);
std::size_t pillow_tap_byte_offset(std::int32_t tap, std::int32_t pixels_per_tap);
bool pillow_vertical_pass_first(std::int32_t input_h, std::int32_t input_w, std::int32_t output_h,
                                std::int32_t output_w);
std::vector<float> mean_pool_rows(const float* rows, std::size_t row_count, std::size_t columns);

} // namespace detail

std::vector<float> preprocess_image(const float* image_pixels, std::int32_t image_height,
                                    std::int32_t image_width, const PreprocessConfig& config);

} // namespace trtmc::ijepa
