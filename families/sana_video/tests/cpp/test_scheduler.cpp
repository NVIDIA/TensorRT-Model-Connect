/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/sana_video/runtime/scheduler.h"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {

void expect_close(double result, double expected, double tolerance) {
    if (!std::isfinite(result) || std::abs(result - expected) > tolerance)
        throw std::runtime_error("unexpected scheduler value");
}

void test_reference_schedule() {
    trtmc::sana_video::FlowScheduler schedule(4);
    const std::vector<int> expected{999, 959, 888, 727};
    for (int timestep : expected) {
        if (schedule.timestep() != timestep)
            throw std::runtime_error("unexpected integer timestep");
        std::vector<float> sample{1.0F};
        const std::vector<float> velocity{0.5F};
        schedule.advance(sample, velocity);
    }
}

void test_constant_velocity() {
    // The analytic solution integrates a constant velocity from initial sigma to zero.
    trtmc::sana_video::FlowScheduler schedule(125);
    std::vector<float> sample{2.0F, -2.0F};
    const std::vector<float> velocity{1.5F, -1.5F};
    for (int step = 0; step < 125; ++step)
        schedule.advance(sample, velocity);
    const double initial_sigma = (8.0 * 0.999) / (1.0 + 7.0 * 0.999);
    // Rounding each sigma to FP16 makes the initial sigma 1 and erases the correct
    // first-step scale even if the rounded trajectory remains finite.
    expect_close(sample[0], 2.0 - 1.5 * initial_sigma, 1.0e-4);
    expect_close(sample[1], -2.0 + 1.5 * initial_sigma, 1.0e-4);
}

bool grid_has_repeated_timestep(int steps) {
    int previous = 1000;
    for (int i = 0; i < steps; ++i) {
        const double sigma = 0.999 * (steps - i) / steps;
        const int timestep = static_cast<int>(8000.0 * sigma / (1.0 + 7.0 * sigma));
        if (timestep >= previous)
            return true;
        previous = timestep;
    }
    return false;
}

void test_rejects_repeated_timesteps() {
    constexpr int kUnsafeSteps = 133;
    if (!grid_has_repeated_timestep(kUnsafeSteps) || grid_has_repeated_timestep(kUnsafeSteps - 1))
        throw std::runtime_error("unexpected strict timestep grid limit");
    trtmc::sana_video::FlowScheduler safe(kUnsafeSteps - 1);
    try {
        trtmc::sana_video::FlowScheduler schedule(kUnsafeSteps);
    } catch (const std::invalid_argument& error) {
        if (std::string_view(error.what()).find("[1, 132]") != std::string_view::npos)
            return;
        throw;
    }
    throw std::runtime_error("scheduler accepted a grid with repeated timesteps");
}

void test_guidance_cancellation() {
    // The FP32 intermediate difference overflows even though the final result is finite.
    expect_close(trtmc::sana_video::guided_velocity(3.0e38F, -3.0e38F, 1.0), -3.0e38F, 0.0);
    expect_close(trtmc::sana_video::guided_velocity(10.0F, 12.0F, 6.0), 22.0, 0.0);
}

} // namespace

int main() {
    try {
        test_reference_schedule();
        test_constant_velocity();
        test_guidance_cancellation();
        test_rejects_repeated_timesteps();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
