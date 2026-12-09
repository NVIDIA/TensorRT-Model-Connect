/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace trtmc::joyimage {

std::vector<float> flow_sigmas(int steps, int train_steps, double shift);
float bf16(float value);
std::vector<float> gaussian(std::size_t count, std::uint64_t seed);
void guide(std::vector<float>& conditional, const std::vector<float>& unconditional,
           std::size_t spatial, double scale);
void euler(std::vector<float>& latents, const std::vector<float>& velocity, float sigma,
           float next_sigma);

inline constexpr std::uint64_t kPosteriorSalt = 0xd1b54a32d192ed03ULL;

} // namespace trtmc::joyimage
