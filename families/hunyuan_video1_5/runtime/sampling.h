/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <vector>

namespace trtmc::hunyuan_video1_5 {

// Shifted FlowMatch Euler sigmas; appends a terminal 0.0 after the last denoising evaluation.
std::vector<float> flow_match_sigmas(int steps, float shift);

struct GuidanceConfig {
    float scale;
};

bool guidance_enabled(double scale) noexcept;

// Applies Diffusers-native CFG in double precision: uncond + scale * (cond - uncond).
void apply_cfg(double scale, std::vector<float>& conditioned,
               const std::vector<float>& unconditioned);

} // namespace trtmc::hunyuan_video1_5
