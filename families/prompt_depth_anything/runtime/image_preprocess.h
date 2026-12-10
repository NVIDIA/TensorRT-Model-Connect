/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once
#include <cstdint>
#include <vector>
namespace trtmc::prompt_depth_anything {
enum class PromptDepthAnythingResample : std::int32_t { kBilinear = 2, kBicubic = 3 };
struct PromptDepthAnythingPreprocessConfig {
    std::int32_t input_image_h{756}, input_image_w{756};
    std::vector<float> image_mean{0.485F, 0.456F, 0.406F};
    std::vector<float> image_std{0.229F, 0.224F, 0.225F};
};
void validate_preprocess_config(const PromptDepthAnythingPreprocessConfig&);

// Contiguous float32 RGB HWC in [0,1], square source only, Pillow resize to CHW.
std::vector<float>
preprocess_prompt_depth_anything_image(const float*, std::int32_t, std::int32_t,
                                       const PromptDepthAnythingPreprocessConfig&);
std::vector<float> resize_prompt_depth(const float*, std::int32_t, std::int32_t, std::int32_t,
                                       std::int32_t);
} // namespace trtmc::prompt_depth_anything
