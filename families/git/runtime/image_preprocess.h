/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>
#include <vector>

namespace trtmc {

// Pillow's filter numbers, as a preprocessor config spells them.
enum class GitResample : std::int32_t { kBilinear = 2, kBicubic = 3 };

struct GitPreprocessConfig {
    std::int32_t input_image_h{224};
    std::int32_t input_image_w{224};
    std::int32_t shortest_edge{224};
    GitResample resample{GitResample::kBicubic};
    std::vector<float> image_mean{0.5F, 0.5F, 0.5F};
    std::vector<float> image_std{0.5F, 0.5F, 0.5F};
};

struct GitResizeShape {
    std::int32_t height;
    std::int32_t width;
};
GitResizeShape git_resize_shape(std::int32_t height, std::int32_t width,
                                const GitPreprocessConfig& config);

// CLIP preprocessing: bicubic shortest-edge resize followed by a center crop.
std::vector<float> preprocess_git_image(const float* image_pixels, std::int32_t image_height,
                                        std::int32_t image_width,
                                        const GitPreprocessConfig& config);

} // namespace trtmc
