/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "trtmc/internal/image.h"

#include <array>
#include <cstdint>
#include <vector>

namespace trtmc::edgetam_video {

inline constexpr std::int32_t kMaxImageDim = 16384;
inline constexpr std::size_t kMaxFramePixels = 64'000'000U;

struct PreprocessConfig {
    std::int32_t image_size{1024};
    double rescale_factor{1.0 / 255.0};
    std::array<float, 3> mean{0.485F, 0.456F, 0.406F};
    std::array<float, 3> std{0.229F, 0.224F, 0.225F};
};

// Validates that image_size, rescale_factor, mean, and std produce finite float32 pixels across
// all 8-bit [0, 255] values under BaseImageProcessorFast's fused normalization.
bool normalization_is_finite(const PreprocessConfig& config);

void validate_preprocess_config(const PreprocessConfig& config);

// Validates and converts a 3-channel RGB ImageView (UInt8 in [0, 255] or Float32 in [0, 1]) to
// contiguous HWC uint8 pixels.
std::vector<std::uint8_t> image_view_to_rgb8(const internal::ImageView& image);

// Separable antialiased bilinear resize on HWC uint8 RGB pixels, matching
// torchvision.transforms.v2.functional.resize(..., BILINEAR, antialias=True).
std::vector<std::uint8_t> resize_uint8_bilinear_aa(const std::uint8_t* rgb, std::int32_t height,
                                                   std::int32_t width, std::int32_t out_height,
                                                   std::int32_t out_width);

// Preprocesses one RGB frame into CHW float32 [3, image_size, image_size] matching
// Sam2VideoVideoProcessor.
std::vector<float> preprocess_frame(const internal::ImageView& image,
                                    const PreprocessConfig& config);

// Separable antialiased bilinear resize on single-channel float32 [in_h, in_w] matching
// torch.nn.functional.interpolate(..., mode="bilinear", align_corners=False, antialias=True).
std::vector<float> resize_float_bilinear_aa(const float* src, std::int32_t in_height,
                                            std::int32_t in_width, std::int32_t out_height,
                                            std::int32_t out_width);

// Non-antialiased half-pixel bilinear resize on CHW float32 [channels, in_h, in_w] matching
// torch.nn.functional.interpolate(..., mode="bilinear", align_corners=False).
std::vector<float> resize_float_bilinear_half_pixel(const float* src, std::int32_t channels,
                                                    std::int32_t in_height, std::int32_t in_width,
                                                    std::int32_t out_height,
                                                    std::int32_t out_width);

// Non-overlapping 4x4 stride-4 convolution matching EdgeTamVideoModel.mask_downsample on
// [1, 1, size, size] -> [1, 1, size / 4, size / 4].
std::vector<float> conv2d_4x4_stride4(const float* src, std::int32_t size,
                                      const std::array<float, 16>& weight, float bias);

} // namespace trtmc::edgetam_video
