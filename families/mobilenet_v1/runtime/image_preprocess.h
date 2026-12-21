/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace trtmc::mobilenet_v1 {

struct PreprocessConfig {
    std::int32_t input_image_h{192};
    std::int32_t input_image_w{192};
    bool do_resize{true};
    std::int32_t resize_shortest_edge{224};
    std::int32_t resize_height{0};
    std::int32_t resize_width{0};
    bool do_center_crop{true};
    std::int32_t crop_height{192};
    std::int32_t crop_width{192};
    bool do_rescale{true};
    double rescale_factor{1.0 / 255.0};
    bool do_normalize{true};
    std::vector<float> image_mean{0.5F, 0.5F, 0.5F};
    std::vector<float> image_std{0.5F, 0.5F, 0.5F};
};

// Reproduces Transformers' MobileNetV1ImageProcessor: optional Pillow 8-bit
// bilinear resize (shortest-edge aspect-preserving or explicit HxW), optional
// center crop (with zero padding if smaller than crop_size), optional rescale,
// and optional per-channel normalization to planar float32 NCHW RGB.
std::vector<float> preprocess_image(const float* image_pixels, std::int32_t image_height,
                                    std::int32_t image_width, const PreprocessConfig& config);

namespace detail {

struct ImageDims {
    std::int32_t height{0};
    std::int32_t width{0};
};

struct TapRange {
    std::int32_t first{0};
    std::int32_t end{0};
};

double pillow_bilinear(double value);

ImageDims resize_output_size(std::int32_t input_h, std::int32_t input_w,
                             const PreprocessConfig& config);

TapRange pillow_tap_range(double center, double support, std::int32_t input_size);

std::size_t pillow_tap_byte_offset(std::int32_t tap, std::int32_t pixels_per_tap);

bool pillow_vertical_pass_first(std::int32_t input_h, std::int32_t input_w, std::int32_t output_h,
                                std::int32_t output_w);

} // namespace detail

} // namespace trtmc::mobilenet_v1
