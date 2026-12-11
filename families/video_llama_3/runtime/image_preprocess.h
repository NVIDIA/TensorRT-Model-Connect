/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once
#include <cstdint>
#include <vector>
namespace trtmc::video_llama_3 {
struct VideoLlama3PreprocessConfig {
    std::int32_t input_image_h{224}, input_image_w{224};
    std::vector<float> image_mean{0.5F, 0.5F, 0.5F};
    std::vector<float> image_std{0.5F, 0.5F, 0.5F};
};
void validate_video_llama_3_preprocess(const VideoLlama3PreprocessConfig&);
// Native-resolution float32 RGB HWC in [0,1], quantized to uint8 then normalized CHW.
std::vector<float> preprocess_video_llama_3_image(const float*, std::int32_t, std::int32_t,
                                                  const VideoLlama3PreprocessConfig&);
} // namespace trtmc::video_llama_3
