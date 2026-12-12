/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <array>
#include <cstdint>
#include <vector>

namespace trtmc::videomt {

struct ImageSize {
    std::int32_t height{0};
    std::int32_t width{0};
};

struct PreprocessConfig {
    std::int32_t height{0};
    std::int32_t width{0};
    double rescale_factor{0.0};
    std::array<float, 3> mean{};
    std::array<float, 3> std{};
};

// ATen v2.12.0 uint8 antialiased bilinear resize (int16 weights, horizontal pass first).
// Input and output are contiguous HWC RGB8.
std::vector<std::uint8_t> resize_uint8_antialias(const std::uint8_t* pixels, ImageSize source,
                                                 ImageSize target);

// True when fused fast-processor normalization produces finite float32 values for all 0..255 bytes.
bool normalization_is_finite(const PreprocessConfig& config);

// Resize the entire input to the square video-processor canvas and normalize to planar RGB.
std::vector<float> preprocess(const std::uint8_t* pixels, std::int32_t height, std::int32_t width,
                              const PreprocessConfig& config);

// Apply bilinear resize to the class scores before taking the first maximum at each pixel.
std::vector<std::int32_t> resize_argmax(const float* scores, std::int32_t classes,
                                        ImageSize score_size, ImageSize out_size);

} // namespace trtmc::videomt
