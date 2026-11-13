/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once
#include <cstdint>
#include <vector>
namespace trtmc::sam_hq {
enum class SamHqResample : std::int32_t { kBilinear = 2, kBicubic = 3 };
struct SamHqPreprocessConfig {
    std::int32_t input_image_h{1024}, input_image_w{1024};
    std::vector<float> image_mean{0.485F, 0.456F, 0.406F};
    std::vector<float> image_std{0.229F, 0.224F, 0.225F};
};
// Contiguous float32 RGB HWC in [0,1], square source only, Pillow resize to CHW.
std::vector<float> preprocess_sam_hq_image(const float*, std::int32_t, std::int32_t,
                                           const SamHqPreprocessConfig&);
} // namespace trtmc::sam_hq
