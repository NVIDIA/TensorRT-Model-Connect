/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once
#include <cstdint>
#include <vector>
namespace trtmc::rf_detr {
struct RfDetrPreprocessConfig {
    std::int32_t input_image_h{560}, input_image_w{560};
    std::vector<double> image_mean{0.485, 0.456, 0.406};
    std::vector<double> image_std{0.229, 0.224, 0.225};
};
void validate_rf_detr_preprocess(const RfDetrPreprocessConfig&);
// Native-resolution float32 RGB HWC in [0,1], quantized to uint8 then normalized CHW.
std::vector<float> preprocess_rf_detr_image(const float*, std::int32_t, std::int32_t,
                                            const RfDetrPreprocessConfig&);
} // namespace trtmc::rf_detr
