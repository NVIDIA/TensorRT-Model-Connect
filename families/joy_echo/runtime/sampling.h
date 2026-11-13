/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace trtmc::joy_echo {
inline constexpr std::array<float, 9> kSigmas{1.F,      .99375F, .9875F,   .98125F, .975F,
                                              .909375F, .725F,   .421875F, 0.F};
class NoiseStream {
  public:
    explicit NoiseStream(uint64_t seed) : state_(seed) {}
    std::vector<float> normal(size_t count) {
        std::vector<float> values(count);
        for (auto& value : values) {
            const double u = uniform(), v = uniform();
            value = static_cast<float>(std::sqrt(-2 * std::log(u)) *
                                       std::cos(6.28318530717958647692 * v));
        }
        return values;
    }

  private:
    double uniform() {
        uint64_t z = (state_ += UINT64_C(0x9e3779b97f4a7c15));
        z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
        z ^= z >> 31;
        return (static_cast<double>(z >> 11) + .5) * 0x1.0p-53;
    }
    uint64_t state_;
};
inline void step(std::vector<float>& sample, const std::vector<float>& velocity, float sigma,
                 float next_sigma, const std::vector<float>& noise) {
    if (sample.size() != velocity.size() || (next_sigma != 0 && noise.size() != sample.size()))
        throw std::invalid_argument("joy_echo invalid DMD operands");
    for (size_t i = 0; i < sample.size(); ++i) {
        const float x0 = sample[i] - velocity[i] * sigma;
        sample[i] = next_sigma == 0 ? x0 : (1.F - next_sigma) * x0 + next_sigma * noise[i];
    }
}
} // namespace trtmc::joy_echo
