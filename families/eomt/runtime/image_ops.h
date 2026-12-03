/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <array>
#include <cstdint>
#include <vector>

namespace trtmc::eomt {

struct ImageSize {
    std::int32_t height{0};
    std::int32_t width{0};
};

struct PreprocessConfig {
    std::int32_t height{0};
    std::int32_t width{0};
    std::int32_t shortest_edge{0};
    std::int32_t longest_edge{0};
    double rescale_factor{0.0};
    std::array<float, 3> mean{};
    std::array<float, 3> std{};
};

// Exact get_size_with_aspect_ratio from Transformers v5.2.0 using deterministic round-half-to-even.
ImageSize processed_size(ImageSize source, std::int32_t shortest_edge, std::int32_t longest_edge);

// ATen v2.12.0 uint8 antialiased bilinear resize (int16 weights, horizontal pass first).
// Input and output are contiguous HWC RGB8.
std::vector<std::uint8_t> resize_uint8_antialias(const std::uint8_t* pixels, ImageSize source,
                                                 ImageSize target);

// True when fused fast-processor normalization produces finite float32 values for all 0..255 bytes.
bool normalization_is_finite(const PreprocessConfig& config);

// EomtImageProcessorFast preprocessing for one 8-bit RGB image:
//   1. aspect-preserving uint8 antialiased bilinear resize to processed_size(),
//   2. bottom-right zero padding to (config.height, config.width),
//   3. fused float32 rescale and normalization into CHW planar layout.
// Stores the unpadded resized dimensions into `*resized_out` when non-null.
std::vector<float> preprocess(const std::uint8_t* pixels, std::int32_t height, std::int32_t width,
                              const PreprocessConfig& config, ImageSize* resized_out = nullptr);

// Crops CHW semantic scores [classes, score_height, score_width] to [classes, valid_height,
// valid_width], resizes bilinearly (torch interpolate, align_corners=False) to (out_height,
// out_width), and returns the first class with the largest resized score at each pixel.
std::vector<std::int32_t> unpad_resize_argmax(const float* scores, std::int32_t classes,
                                              ImageSize score_size, ImageSize valid_size,
                                              ImageSize out_size);

} // namespace trtmc::eomt
