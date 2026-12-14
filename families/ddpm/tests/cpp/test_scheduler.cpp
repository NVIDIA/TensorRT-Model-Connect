/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/ddpm/runtime/scheduler.h"

#include <stdexcept>

int main() {
    trtmc::ddpm::Scheduler scheduler({0.9F, 0.7F, 0.5F, 0.3F});
    if (scheduler.timesteps(2) != std::vector<std::int32_t>{2, 0})
        throw std::runtime_error("DDPM leading timestep spacing changed");
    bool rejected = false;
    try {
        scheduler.timesteps(5);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    if (!rejected)
        throw std::runtime_error("DDPM accepted more inference than training steps");
    trtmc::ddpm::GaussianStream first(7), second(7);
    float sample = 0.5F;
    const float noise = 0.0F;
    scheduler.step(&sample, &noise, 1, 0, -1, first);
    // The last step has no stochastic variance and targets clipped x_0.
    if (std::abs(sample - 0.5F / std::sqrt(0.9F)) > 1e-6F || first.next() != second.next())
        throw std::runtime_error("DDPM final-step mean or RNG consumption changed");
    return 0;
}
