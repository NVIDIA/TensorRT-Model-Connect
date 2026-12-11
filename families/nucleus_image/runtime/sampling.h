/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>
namespace trtmc::nucleus_image {
// The published pipeline negates its transformer's prediction before passing
// it to the FlowMatch scheduler; sigma_delta is the scheduler's signed step.
inline float euler_step(float latent, float prediction, float sigma_delta) {
    return latent - sigma_delta * prediction;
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
// The source rescales CFG independently over each packed 16x2x2 latent patch.
inline void normalized_guidance(std::vector<float>& conditional, const std::vector<float>& negative,
                                float scale) {
    for (size_t y = 0; y < 32; ++y) {
        for (size_t x = 0; x < 32; ++x) {
            double conditional_sum = 0, guided_sum = 0;
            std::array<double, 64> guided_patch{};
            size_t offset = 0;
            for (size_t c = 0; c < 16; ++c)
                for (size_t dy = 0; dy < 2; ++dy)
                    for (size_t dx = 0; dx < 2; ++dx) {
                        const size_t i = (c * 64 + 2 * y + dy) * 64 + 2 * x + dx;
                        const double value = conditional[i];
                        const double guided = negative[i] + scale * (value - negative[i]);
                        conditional_sum += value * value;
                        guided_sum += guided * guided;
                        guided_patch[offset++] = guided;
                    }
            const double ratio = guided_sum == 0 ? 0 : std::sqrt(conditional_sum / guided_sum);
            offset = 0;
            for (size_t c = 0; c < 16; ++c)
                for (size_t dy = 0; dy < 2; ++dy)
                    for (size_t dx = 0; dx < 2; ++dx)
                        conditional[(c * 64 + 2 * y + dy) * 64 + 2 * x + dx] =
                            static_cast<float>(guided_patch[offset++] * ratio);
        }
    }
}
} // namespace trtmc::nucleus_image
