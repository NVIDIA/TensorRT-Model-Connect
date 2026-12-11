/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>
#include <vector>

namespace trtmc::lumina2 {

std::vector<float> flow_match_sigmas(int steps, double shift);
std::vector<float> initial_noise(std::uint32_t seed, std::size_t size);
void guide(std::vector<float>& positive, const std::vector<float>& negative, float guidance,
           std::size_t width);
void euler_step(std::vector<float>& latent, const std::vector<float>& velocity, float delta);

} // namespace trtmc::lumina2
