/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <vector>

namespace trtmc::longcat_image {

inline constexpr float kVaeScale = 0.3611F;
inline constexpr float kVaeShift = 0.1159F;

float round_bf16(float value);
float decode_latent(float value);
std::vector<float> schedule(int steps, int image_tokens);
std::vector<float> pack_latents(const std::vector<float>& latent, int height, int width);
std::vector<float> unpack_latents(const std::vector<float>& packed, int height, int width);
float guided_velocity(float positive, float negative, float scale);
float euler_step(float input, float velocity, float sigma, float next_sigma);

} // namespace trtmc::longcat_image
