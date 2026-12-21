/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
namespace trtmc::easyanimate {
struct ScheduleStep {
    float time{}, delta{};
};

inline void validate_schedule(const std::vector<ScheduleStep>& steps, size_t count) {
    if (steps.size() != count)
        throw std::invalid_argument("easyanimate schedule length is invalid");
    for (size_t i = 0; i < count; ++i) {
        const auto& step = steps[i];
        const float next_time = i + 1 < count ? steps[i + 1].time : 0.0F;
        // Flow Euler uses timestep = 1000 * sigma and a terminal sigma of zero.
        const float expected_delta = (next_time - step.time) / 1000.0F;
        if (!std::isfinite(step.time) || step.time < 0 || step.time > 1000 ||
            !std::isfinite(step.delta) || step.delta >= 0 ||
            std::abs(step.delta - expected_delta) > 2 * std::numeric_limits<float>::epsilon())
            throw std::invalid_argument("easyanimate schedule coefficients are invalid");
    }
}

inline std::vector<float> initial_noise(uint64_t seed, size_t count) {
    auto next = [&]() {
        uint64_t z = (seed += UINT64_C(0x9e3779b97f4a7c15));
        z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
        return z ^ (z >> 31);
    };
    auto uniform = [&]() { return (static_cast<double>(next() >> 11) + .5) * 0x1.0p-53; };
    std::vector<float> result(count);
    for (auto& value : result) {
        const double u = uniform(), v = uniform();
        value =
            static_cast<float>(std::sqrt(-2 * std::log(u)) * std::cos(6.28318530717958647692 * v));
    }
    return result;
}
} // namespace trtmc::easyanimate
