/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/sana_video/runtime/scheduler.h"

#include <cmath>
#include <stdexcept>

namespace trtmc::sana_video {
namespace {

constexpr int kTrainSteps = 1000;
constexpr double kFlowShift = 8.0;

double log_snr(double sigma) {
    return std::log1p(-sigma) - std::log(sigma);
}

} // namespace

FlowScheduler::FlowScheduler(int steps) {
    if (steps < 1 || steps > kMaxInferenceSteps)
        throw std::invalid_argument("SANA-Video inference steps must be in [1, 132]");
    sigmas_.reserve(static_cast<std::size_t>(steps) + 1);
    timesteps_.reserve(steps);
    for (int step = 0; step < steps; ++step) {
        const double sigma = (1.0 - 1.0 / kTrainSteps) * (steps - step) / steps;
        const double shifted = kFlowShift * sigma / (1.0 + (kFlowShift - 1.0) * sigma);
        const int timestep = static_cast<int>(shifted * kTrainSteps);
        if (!timesteps_.empty() && timestep >= timesteps_.back())
            throw std::invalid_argument("SANA-Video step count repeats an integer timestep");
        timesteps_.push_back(timestep);
        // Diffusers stores the shifted grid in FP32 and computes timesteps before the cast.
        sigmas_.push_back(static_cast<float>(shifted));
    }
    sigmas_.push_back(0.0);
}

int FlowScheduler::timestep() const {
    return timesteps_.at(step_);
}

void FlowScheduler::advance(std::vector<float>& sample, const std::vector<float>& velocity) {
    if (sample.empty() || sample.size() != velocity.size() ||
        (!previous_clean_.empty() && sample.size() != previous_clean_.size()))
        throw std::invalid_argument("SANA-Video scheduler tensor sizes do not match");
    if (step_ >= timesteps_.size())
        throw std::logic_error("SANA-Video scheduler has no remaining steps");

    const double sigma = sigmas_[step_];
    const double next_sigma = sigmas_[step_ + 1];
    const double sample_weight = next_sigma / sigma;
    // For flow sigmas alpha = 1 - sigma, so alpha_next * (1 - exp(-h))
    // simplifies to 1 - next_sigma / sigma and also handles terminal sigma 0.
    const double clean_weight = (sigma - next_sigma) / sigma;
    const bool midpoint = step_ > 0 && next_sigma > 0.0;
    double correction = 0.0;
    if (midpoint) {
        const double current_log_snr = log_snr(sigma);
        const double h = log_snr(next_sigma) - current_log_snr;
        const double previous_h = current_log_snr - log_snr(sigmas_[step_ - 1]);
        correction = 0.5 * clean_weight * (h / previous_h);
    }

    previous_clean_.resize(sample.size());
    for (std::size_t index = 0; index < sample.size(); ++index) {
        const double clean = sample[index] - sigma * velocity[index];
        const double next = sample_weight * sample[index] + clean_weight * clean +
                            correction * (clean - previous_clean_[index]);
        previous_clean_[index] = clean;
        sample[index] = static_cast<float>(next);
    }
    ++step_;
}

float guided_velocity(float unconditioned, float conditioned, double scale) {
    return static_cast<float>(unconditioned +
                              scale * (static_cast<double>(conditioned) - unconditioned));
}

} // namespace trtmc::sana_video
