/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>
#include <vector>

namespace trtmc::janus {

// Pillow's filter numbers, as a preprocessor config spells them.
enum class JanusResample : std::int32_t { kBilinear = 2, kBicubic = 3 };

struct JanusPreprocessConfig {
    std::int32_t input_image_h{384};
    std::int32_t input_image_w{384};
    std::int32_t min_size{14};
    JanusResample resample{JanusResample::kBicubic};
    std::vector<float> image_mean{0.5F, 0.5F, 0.5F};
    std::vector<float> image_std{0.5F, 0.5F, 0.5F};
};

struct JanusResizeShape {
    std::int32_t height{0}, width{0}, pad_top{0}, pad_left{0};
};

JanusResizeShape compute_janus_resize_shape(std::int32_t height, std::int32_t width,
                                            const JanusPreprocessConfig& config);

// Bicubic resize preserving aspect ratio, then centered gray padding. Inputs
// are contiguous float32 RGB HWC in [0,1]; output is normalized CHW.
std::vector<float> preprocess_janus_image(const float* image_pixels, std::int32_t image_height,
                                          std::int32_t image_width,
                                          const JanusPreprocessConfig& config);

} // namespace trtmc::janus
