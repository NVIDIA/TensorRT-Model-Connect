/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>
#include <vector>

namespace trtmc::longcat_video_avatar {

// Aspect-preserving resize + center-crop (resize_mode="crop") matching diffusers VideoProcessor
// and normalize uint8 RGB [0, 255] to float32 CHW [-1, 1] of shape [1, 3, 1, dst_h, dst_w].
std::vector<float> preprocess_conditioning_image(const std::uint8_t* rgb_hwc, std::int32_t src_w,
                                                 std::int32_t src_h, std::int32_t src_channels,
                                                 std::int32_t dst_w, std::int32_t dst_h);

// Convert decoded VAE frames [T, 3, H, W] in [-1, 1] float32 to interleaved RGB uint8 [T, H, W, 3].
void postprocess_video_frames(const float* chw_frames, std::int32_t num_frames, std::int32_t height,
                              std::int32_t width, std::uint8_t* dst_rgb);

} // namespace trtmc::longcat_video_avatar
