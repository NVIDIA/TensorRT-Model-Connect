/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>
#include <vector>

namespace trtmc::lw_detr {

struct PreprocessConfig {
    std::int32_t input_image_h{640};
    std::int32_t input_image_w{640};
    std::vector<float> image_mean{0.485F, 0.456F, 0.406F};
    std::vector<float> image_std{0.229F, 0.224F, 0.225F};
};

void validate_preprocess_config(const PreprocessConfig& config);

std::vector<float> preprocess_image(const float* image_pixels, std::int32_t image_height,
                                    std::int32_t image_width, const PreprocessConfig& config);

} // namespace trtmc::lw_detr
