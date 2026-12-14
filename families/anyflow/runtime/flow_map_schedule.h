/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cmath>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <vector>

namespace trtmc::anyflow {

struct FlowMapStep {
    double source_timestep;
    double target_timestep;
    double interval;

    void advance(std::span<float> latents, std::span<const float> velocity) const {
        if (latents.size() != velocity.size())
            throw std::invalid_argument("FlowMap velocity shape must match the latents");
        for (std::size_t i = 0; i < latents.size(); ++i) {
            // The reference promotes both operations to the schedule's float64 type.
            latents[i] = static_cast<float>(
                std::fma(-interval, static_cast<double>(velocity[i]), latents[i]));
        }
    }
};

class FlowMapSchedule {
  public:
    FlowMapSchedule(int steps, int train_timesteps, double shift)
        : train_timesteps_(train_timesteps) {
        if (train_timesteps <= 0 || steps <= 0 || steps > train_timesteps ||
            !std::isfinite(shift) || shift <= 0)
            throw std::invalid_argument("Invalid FlowMap Euler schedule");

        sigmas_.reserve(static_cast<std::size_t>(steps) + 1);
        sigmas_.push_back(1.0);
        for (int i = 1; i < steps; ++i) {
            const double sigma = static_cast<double>(steps - i) / steps;
            const double shifted = (shift * sigma) / ((1.0 - sigma) + shift * sigma);
            if (!(shifted > 0.0 && shifted < sigmas_.back()))
                throw std::invalid_argument("FlowMap Euler schedule must be strictly decreasing");
            sigmas_.push_back(shifted);
        }
        sigmas_.push_back(0.0);
    }

    FlowMapStep step(std::size_t index) const {
        if (index >= sigmas_.size() - 1)
            throw std::out_of_range("FlowMap step is outside the schedule");
        const double source = sigmas_[index];
        const double target = sigmas_[index + 1];
        return {source * train_timesteps_, target * train_timesteps_, source - target};
    }

  private:
    int train_timesteps_;
    std::vector<double> sigmas_;
};

} // namespace trtmc::anyflow
