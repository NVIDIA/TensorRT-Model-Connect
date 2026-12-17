/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once
#include <cstdint>
#include <vector>
namespace trtmc::vipllava {
struct VipLlavaPreprocessConfig {
    std::int32_t input_image_h{336}, input_image_w{336};
    std::vector<float> image_mean{0.48145466F, 0.4578275F, 0.40821073F};
    std::vector<float> image_std{0.26862954F, 0.26130258F, 0.27577711F};
};
void validate_vipllava_preprocess(const VipLlavaPreprocessConfig&);
// Native-resolution float32 RGB HWC in [0,1], quantized to uint8 then normalized CHW.
std::vector<float> preprocess_vipllava_image(const float*, std::int32_t, std::int32_t,
                                             const VipLlavaPreprocessConfig&);
} // namespace trtmc::vipllava
