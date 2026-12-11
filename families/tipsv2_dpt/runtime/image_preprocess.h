/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once
#include <cstdint>
#include <vector>
namespace trtmc::tipsv2_dpt {
struct Tipsv2DptPreprocessConfig {
    std::int32_t input_image_h{448}, input_image_w{448};
    std::vector<float> image_mean{0.0F, 0.0F, 0.0F};
    std::vector<float> image_std{1.0F, 1.0F, 1.0F};
};
void validate_tipsv2_dpt_preprocess(const Tipsv2DptPreprocessConfig&);
// Native-resolution float32 RGB HWC in [0,1], quantized to uint8 then normalized CHW.
std::vector<float> preprocess_tipsv2_dpt_image(const float*, std::int32_t, std::int32_t,
                                               const Tipsv2DptPreprocessConfig&);
} // namespace trtmc::tipsv2_dpt
