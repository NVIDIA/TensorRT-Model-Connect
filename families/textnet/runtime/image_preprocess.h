/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstdint>
#include <vector>

namespace trtmc {

struct TextnetPreprocessConfig {
    std::int32_t shortest_edge{640};
    std::int32_t max_image_side{1280};
    std::vector<float> image_mean{0.485F, 0.456F, 0.406F};
    std::vector<float> image_std{0.229F, 0.224F, 0.225F};
};

struct TextnetResizeShape {
    std::int32_t height{0}, width{0};
};

TextnetResizeShape compute_textnet_resize_shape(std::int32_t height, std::int32_t width,
                                                const TextnetPreprocessConfig& config);
std::vector<float> preprocess_textnet_image(const float* pixels, std::int32_t height,
                                            std::int32_t width,
                                            const TextnetPreprocessConfig& config);
} // namespace trtmc
