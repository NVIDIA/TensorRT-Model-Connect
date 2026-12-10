/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>
#include <vector>

namespace trtmc {

struct LevitPreprocessConfig {
    std::int32_t input_image_h{224};
    std::int32_t input_image_w{224};
    std::int32_t shortest_edge{256};
    std::vector<float> image_mean{0.485F, 0.456F, 0.406F};
    std::vector<float> image_std{0.229F, 0.224F, 0.225F};
};

struct LevitResizeShape {
    std::int32_t height{0};
    std::int32_t width{0};
};

// Shortest edge to shortest_edge, the other edge floored. Exposed so the unit
// test can pin the rounding rule without running an engine.
LevitResizeShape compute_levit_resize_shape(std::int32_t image_height, std::int32_t image_width,
                                            const LevitPreprocessConfig& config);

std::vector<float> preprocess_levit_image(const float* image_pixels, std::int32_t image_height,
                                          std::int32_t image_width,
                                          const LevitPreprocessConfig& config);

} // namespace trtmc
