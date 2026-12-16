/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <array>
#include <cstdint>
#include <vector>

namespace trtmc::omdet_turbo {

struct PreprocessConfig {
    std::int32_t input_image_h{640};
    std::int32_t input_image_w{640};
    std::array<float, 3> image_mean{123.675F, 116.28F, 103.53F};
    std::array<float, 3> image_std{58.395F, 57.12F, 57.375F};
    float pixel_scale{255.0F};
};

// Resize RGB float32 HWC pixels in [0, 1] with Pillow-compatible separable
// bilinear filtering, rescale by pixel_scale, and normalize to NCHW float32.
std::vector<float> preprocess_image(const float* pixels, std::int32_t image_height,
                                    std::int32_t image_width, const PreprocessConfig& config);

} // namespace trtmc::omdet_turbo
