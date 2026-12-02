/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>
#include <vector>

namespace trtmc::hunyuandit {

struct DdpmStep {
    std::int32_t timestep;
    float sample_scale;
    float velocity_scale;
    float noise_scale;

    float apply(float sample, float velocity, float noise) const {
        return sample_scale * sample + velocity_scale * velocity + noise_scale * noise;
    }
};

// Leading timesteps, scaled-linear betas, velocity prediction and fixed-small variance.
std::vector<DdpmStep> make_schedule(std::int32_t num_steps);

} // namespace trtmc::hunyuandit
