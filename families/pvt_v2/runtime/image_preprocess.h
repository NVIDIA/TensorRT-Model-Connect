/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>
#include <vector>

namespace trtmc {

// Pillow's filter numbers, as a preprocessor config spells them.
enum class PvtV2Resample : std::int32_t { kBilinear = 2, kBicubic = 3 };

struct PvtV2PreprocessConfig {
    std::int32_t input_image_h{224};
    std::int32_t input_image_w{224};
    PvtV2Resample resample{PvtV2Resample::kBilinear};
    std::vector<float> image_mean{0.5F, 0.5F, 0.5F};
    std::vector<float> image_std{0.5F, 0.5F, 0.5F};
};

void validate_pvt_v2_preprocess(const PvtV2PreprocessConfig& config);

// PVTv2 squashes the whole image onto the square: no aspect-ratio preservation
// and no centre crop. Exposed so the unit test can pin both the framing and
// the choice of filter without running an engine.
std::vector<float> preprocess_pvt_v2_image(const float* image_pixels, std::int32_t image_height,
                                           std::int32_t image_width,
                                           const PvtV2PreprocessConfig& config);

} // namespace trtmc
