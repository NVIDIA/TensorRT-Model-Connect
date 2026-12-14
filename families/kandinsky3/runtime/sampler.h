/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace trtmc::kandinsky3 {

inline std::vector<int> timesteps(int steps) {
    if (steps < 1 || steps > 100)
        throw std::invalid_argument("Kandinsky 3 num_steps must be in [1, 100]");
    const int ratio = 1000 / steps;
    std::vector<int> result;
    result.reserve(steps);
    for (int i = steps - 1; i >= 0; --i)
        result.push_back(i * ratio + 1);
    return result;
}

inline float guided_epsilon(float positive, float negative, float scale) {
    return (scale + 1.0F) * positive - scale * negative;
}

class DdpmStep {
  public:
    DdpmStep(float alpha, float previous_alpha)
        : noise_at_t_(std::sqrt(1.0F - alpha)), signal_at_t_(std::sqrt(alpha)) {
        const float relative_alpha = alpha / previous_alpha;
        const float relative_beta = 1.0F - relative_alpha;
        const float remaining_noise = 1.0F - alpha;
        const float previous_noise = 1.0F - previous_alpha;
        original_part_ = std::sqrt(previous_alpha) * relative_beta / remaining_noise;
        sample_part_ = std::sqrt(relative_alpha) * previous_noise / remaining_noise;
        deviation_ = std::sqrt(std::max(1e-20F, previous_noise * relative_beta / remaining_noise));
    }

    float update(float sample, float epsilon, float gaussian) const {
        const float original =
            std::clamp((sample - noise_at_t_ * epsilon) / signal_at_t_, -1.0F, 1.0F);
        return original_part_ * original + sample_part_ * sample + deviation_ * gaussian;
    }

  private:
    float noise_at_t_;
    float signal_at_t_;
    float original_part_;
    float sample_part_;
    float deviation_;
};

// SplitMix64 uniforms and paired Box-Muller draws give a seed stream that
// the independent diffusion reference can replay across standard libraries.
class Gaussian {
  public:
    explicit Gaussian(std::uint32_t seed) : state_(seed) {}

    float next() {
        if (has_spare_) {
            has_spare_ = false;
            return spare_;
        }
        const double radius = std::sqrt(-2.0 * std::log(uniform_open()));
        const double angle = 6.2831853071795864769 * uniform_open();
        spare_ = static_cast<float>(radius * std::sin(angle));
        has_spare_ = true;
        return static_cast<float>(radius * std::cos(angle));
    }

  private:
    double uniform_open() {
        std::uint64_t value = (state_ += 0x9E3779B97F4A7C15ULL);
        value = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9ULL;
        value = (value ^ (value >> 27)) * 0x94D049BB133111EBULL;
        value ^= value >> 31;
        return (static_cast<double>(value >> 12) + 0.5) * 0x1p-52;
    }

    std::uint64_t state_;
    float spare_{0.0F};
    bool has_spare_{false};
};

} // namespace trtmc::kandinsky3
