/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <array>
#include <cstdint>
#include <vector>

namespace trtmc {

struct DeitPreprocessConfig {
    std::int32_t image_size;
    std::int32_t resize_size;
    std::array<float, 3> image_mean;
    std::array<float, 3> image_std;
};

void validate_deit_preprocess_config(const DeitPreprocessConfig& config);

std::vector<float> preprocess_deit_image(const float* image_pixels, std::int32_t image_height,
                                         std::int32_t image_width,
                                         const DeitPreprocessConfig& config);

} // namespace trtmc
