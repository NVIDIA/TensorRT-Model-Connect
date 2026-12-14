/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace trtmc::omnigen {

constexpr float kVaeScale = 0.13025F;
constexpr std::uint32_t kSourceSeed = 0x45cc581d;
constexpr std::uint32_t kImageGuidanceSeed = 0xef959ed9;
float round_bf16(float value);
float guided_velocity(float positive, float negative, float image, float text_scale,
                      float image_scale);
float euler_step(float latent, float velocity, float sigma, float next);
std::vector<float> schedule(int steps);
std::vector<float> gaussian_noise(std::size_t count, std::uint32_t seed);

} // namespace trtmc::omnigen
