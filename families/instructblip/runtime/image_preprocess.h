/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>
#include <vector>

namespace trtmc {

// Pillow's filter numbers, as a preprocessor config spells them.
enum class InstructBlipResample : std::int32_t { kBilinear = 2, kBicubic = 3 };

struct InstructBlipPreprocessConfig {
    std::int32_t input_image_h{224};
    std::int32_t input_image_w{224};
    InstructBlipResample resample{InstructBlipResample::kBilinear};
    std::vector<float> image_mean{0.5F, 0.5F, 0.5F};
    std::vector<float> image_std{0.5F, 0.5F, 0.5F};
};

// InstructBLIP resizes both axes to the checkpoint dimensions before normalization.
std::vector<float> preprocess_instructblip_image(const float* image_pixels,
                                                 std::int32_t image_height,
                                                 std::int32_t image_width,
                                                 const InstructBlipPreprocessConfig& config);

} // namespace trtmc
