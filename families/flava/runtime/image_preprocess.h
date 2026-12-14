/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>
#include <vector>

namespace trtmc {

struct FlavaPreprocessConfig {
    std::int32_t input_image_h{224};
    std::int32_t input_image_w{224};
    std::int32_t shortest_edge{224};
    std::vector<float> image_mean{0.485F, 0.456F, 0.406F};
    std::vector<float> image_std{0.229F, 0.224F, 0.225F};
};

struct FlavaResizeShape {
    std::int32_t height{0};
    std::int32_t width{0};
};

// Whole-image resize to input_image_h by input_image_w.
FlavaResizeShape compute_flava_resize_shape(std::int32_t image_height, std::int32_t image_width,
                                            const FlavaPreprocessConfig& config);

std::vector<float> preprocess_flava_image(const float* image_pixels, std::int32_t image_height,
                                          std::int32_t image_width,
                                          const FlavaPreprocessConfig& config);

} // namespace trtmc
