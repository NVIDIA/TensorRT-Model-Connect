/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace trtmc::kandinsky22 {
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
inline float ddpm_step(float sample, float prediction, float noise, float alpha_sqrt,
                       float beta_sqrt, float original_coeff, float sample_coeff, float noise_std) {
    const float original = std::clamp((sample - beta_sqrt * prediction) / alpha_sqrt, -1.0F, 1.0F);
    return original_coeff * original + sample_coeff * sample + noise_std * noise;
}
} // namespace trtmc::kandinsky22
