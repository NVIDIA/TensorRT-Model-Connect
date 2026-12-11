/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/skyreels_v2/runtime/unipc.h"

#include <cmath>
#include <iostream>
#include <vector>

int main() {
    trtmc::skyreels_v2::UniPC scheduler(4);
    const std::vector<int> expected_timesteps{999, 960, 889, 728};
    for (std::size_t i = 0; i < expected_timesteps.size(); ++i) {
        if (scheduler.timestep(i) != expected_timesteps[i]) {
            std::cerr << "Unexpected SkyReels timestep at " << i << '\n';
            return 1;
        }
    }
    std::vector<float> latents{0.5F, -2.0F};
    const std::vector<float> velocity{2.0F, -3.0F};
    for (std::size_t i = 0; i < expected_timesteps.size(); ++i)
        scheduler.step(velocity, latents);
    if (!std::isfinite(latents[0]) || !std::isfinite(latents[1]) ||
        std::abs(latents[0] + 1.499998F) > 1e-5F || std::abs(latents[1] - 0.999997F) > 1e-5F) {
        std::cerr << "UniPC should integrate a constant velocity to sigma zero\n";
        return 1;
    }
    return 0;
}
