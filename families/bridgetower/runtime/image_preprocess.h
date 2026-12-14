/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <array>
#include <cstdint>
#include <vector>

namespace trtmc::bridgetower {

struct PreprocessConfig {
    std::int32_t shortest_edge{294};
    std::int32_t crop_size{294};
    std::int32_t size_divisor{32};
    std::int32_t resample{3};
    float rescale_factor{1.0F / 255.0F};
    std::array<float, 3> image_mean{0.48145466F, 0.4578275F, 0.40821073F};
    std::array<float, 3> image_std{0.26862954F, 0.26130258F, 0.27577711F};
};

struct ResizeShape {
    std::int32_t height{0};
    std::int32_t width{0};
};

ResizeShape compute_resize_shape(std::int32_t input_h, std::int32_t input_w,
                                 std::int32_t shortest_edge, std::int32_t size_divisor);

// Converts contiguous HWC float32 RGB in [0, 1] (decoded RGB8 image contract: each sample is
// rounded to the nearest 8-bit integer via std::lround(static_cast<double>(v) * 255.0) so decoded
// k/255.0F samples round-trip exactly across all 256 byte levels) to CHW float32
// [3, crop_size, crop_size] following BridgeTowerImageProcessor: Pillow 13.0.0 8-bit bicubic
// resize, zero-padded center crop, rescale, and per-channel normalization.
std::vector<float> preprocess_image(const float* image_pixels, std::int32_t image_height,
                                    std::int32_t image_width, const PreprocessConfig& config);

} // namespace trtmc::bridgetower
