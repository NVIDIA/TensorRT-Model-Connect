/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <vector>

namespace trtmc::ddpm {

// Define the host noise stream explicitly, independent of standard-library
// normal_distribution implementations: MT19937 uint32 draws and Box-Muller
// pairs, cosine first. Explicit initial_latents do not consume this stream.
class GaussianStream {
  public:
    explicit GaussianStream(std::uint32_t seed) : engine_(seed) {}
    float next() {
        if (have_spare_) {
            have_spare_ = false;
            return spare_;
        }
        const double u = (static_cast<double>(engine_()) + 0.5) / 4294967296.0;
        const double v = (static_cast<double>(engine_()) + 0.5) / 4294967296.0;
        const double radius = std::sqrt(-2.0 * std::log(u));
        const double angle = 6.2831853071795864769 * v;
        spare_ = static_cast<float>(radius * std::sin(angle));
        have_spare_ = true;
        return static_cast<float>(radius * std::cos(angle));
    }

  private:
    std::mt19937 engine_;
    bool have_spare_{false};
    float spare_{0};
};

class Scheduler {
  public:
    explicit Scheduler(std::vector<float> alphas) : alphas_(std::move(alphas)) {
        if (alphas_.size() < 2)
            throw std::invalid_argument("ddpm requires at least two training steps");
        float previous = 1.0F;
        for (const float alpha : alphas_) {
            if (!std::isfinite(alpha) || alpha <= 0 || alpha >= 1 || alpha > previous)
                throw std::invalid_argument("ddpm invalid cumulative alpha schedule");
            previous = alpha;
        }
    }

    std::vector<std::int32_t> timesteps(std::int32_t count) const {
        if (count <= 0 || static_cast<std::size_t>(count) > alphas_.size())
            throw std::invalid_argument("ddpm inference steps exceed training schedule");
        const auto stride = static_cast<std::int32_t>(alphas_.size()) / count;
        std::vector<std::int32_t> result;
        for (auto index = count - 1; index >= 0; --index)
            result.push_back(index * stride);
        return result;
    }

    void step(float* sample, const float* epsilon, std::size_t count, std::int32_t timestep,
              std::int32_t previous, GaussianStream& random) const {
        const float alpha = alphas_.at(timestep);
        const float alpha_previous = previous >= 0 ? alphas_.at(previous) : 1.0F;
        const float beta = 1.0F - alpha;
        const float beta_previous = 1.0F - alpha_previous;
        const float current_alpha = alpha / alpha_previous;
        const float current_beta = 1.0F - current_alpha;
        const float original_coeff = std::sqrt(alpha_previous) * current_beta / beta;
        const float sample_coeff = std::sqrt(current_alpha) * beta_previous / beta;
        const float noise_coeff = std::sqrt(current_beta); // fixed_large variance
        for (std::size_t index = 0; index < count; ++index) {
            const float original = std::clamp(
                (sample[index] - std::sqrt(beta) * epsilon[index]) / std::sqrt(alpha), -1.0F, 1.0F);
            const float mean = original_coeff * original + sample_coeff * sample[index];
            sample[index] = mean + (timestep > 0 ? noise_coeff * random.next() : 0.0F);
        }
    }

    std::int32_t training_steps() const { return static_cast<std::int32_t>(alphas_.size()); }

  private:
    std::vector<float> alphas_;
};

} // namespace trtmc::ddpm
