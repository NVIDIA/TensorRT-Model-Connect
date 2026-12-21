/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <array>
#include <cstdint>
#include <vector>

namespace trtmc::edgetam {

struct ImageSize {
    std::int32_t height{0};
    std::int32_t width{0};
};

struct PreprocessConfig {
    std::int32_t image_size{0};
    double rescale_factor{0.0};
    std::array<float, 3> mean{};
    std::array<float, 3> std{};
};

// True when fused uint8 and float32 normalization produce finite float32 values over valid inputs.
bool normalization_is_finite(const PreprocessConfig& config);

// ATen v2.12.0 uint8 antialiased bilinear resize (int16 weights, horizontal pass first).
// Input and output are contiguous HWC RGB8.
std::vector<std::uint8_t> resize_uint8_antialias(const std::uint8_t* pixels, ImageSize source,
                                                 ImageSize target);

// ATen v2.12.0 float32 antialiased bilinear resize (float64 weights, horizontal pass first).
// Input and output are contiguous HWC RGB float32.
std::vector<float> resize_float32_antialias(const float* pixels, ImageSize source,
                                            ImageSize target);

// Sam2ImageProcessorFast preprocessing for one 8-bit RGB image -> CHW float32 [3, S, S].
std::vector<float> preprocess_uint8(const std::uint8_t* pixels, std::int32_t height,
                                    std::int32_t width, const PreprocessConfig& config);

// Sam2ImageProcessorFast preprocessing for one float32 [0, 1] RGB image -> CHW float32 [3, S, S].
std::vector<float> preprocess_float32(const float* pixels, std::int32_t height, std::int32_t width,
                                      const PreprocessConfig& config);

// Bilinear mask upsampling matching torch.nn.functional.interpolate(mode="bilinear",
// align_corners=False) on [num_masks, src_h, src_w] -> [num_masks, dst_h, dst_w].
std::vector<float> upsample_masks_bilinear(const float* masks, std::int32_t num_masks,
                                           ImageSize source, ImageSize target);

} // namespace trtmc::edgetam
