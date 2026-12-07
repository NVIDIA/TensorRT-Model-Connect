/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>
#include <vector>

namespace trtmc {

// Pillow's filter numbers, as a preprocessor config spells them.
enum class VitMaeResample : std::int32_t { kBilinear = 2, kBicubic = 3 };

struct VitMaePreprocessConfig {
    std::int32_t input_image_h{224};
    std::int32_t input_image_w{224};
    VitMaeResample resample{VitMaeResample::kBilinear};
    std::vector<float> image_mean{0.5F, 0.5F, 0.5F};
    std::vector<float> image_std{0.5F, 0.5F, 0.5F};
};

void validate_vit_mae_preprocess(const VitMaePreprocessConfig& config);

// Limit each source dimension to 8192 and the source and resize scratch to
// 16 Mi-pixels each. Validate before reading the source pixels.
void validate_vit_mae_image_size(std::int32_t height, std::int32_t width,
                                 const VitMaePreprocessConfig& config);

// ViT-MAE squashes the whole image onto the square: no aspect-ratio preservation
// and no centre crop. Exposed so the unit test can pin both the framing and
// the choice of filter without running an engine.
std::vector<float> preprocess_vit_mae_image(const float* image_pixels, std::int32_t image_height,
                                            std::int32_t image_width,
                                            const VitMaePreprocessConfig& config);

} // namespace trtmc
