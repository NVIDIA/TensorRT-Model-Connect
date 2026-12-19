/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

namespace trtmc::skyreels_v2 {

// UniPC BH2, order two, with flow prediction and a first-order terminal update.
// SkyReels' model card sets the pipeline's flow shift to eight.
class UniPC {
  public:
    explicit UniPC(int steps) {
        if (steps < 1 || steps > 50)
            throw std::invalid_argument("SkyReels V2 steps must be between 1 and 50");
        for (int step = 0; step < steps; ++step) {
            const double raw = 1.0 - 0.999 * step / steps;
            const double shifted = step == 0 ? 0.999999 : 8.0 * raw / (1.0 + 7.0 * raw);
            timesteps_.push_back(static_cast<int>(shifted * 1000.0));
            sigmas_.push_back(static_cast<float>(shifted));
        }
        sigmas_.push_back(0);
    }

    int timestep(std::size_t step) const { return timesteps_.at(step); }

    void step(const std::vector<float>& velocity, std::vector<float>& sample) {
        if (step_ >= timesteps_.size() || velocity.size() != sample.size() || sample.empty() ||
            (!previous_model_.empty() && previous_model_.size() != sample.size()))
            throw std::invalid_argument("Invalid UniPC step or sample shape");

        const double sigma = sigmas_[step_];
        std::vector<float> model(sample.size());
        for (std::size_t i = 0; i < sample.size(); ++i) {
            model[i] = static_cast<float>(static_cast<double>(sample[i]) - sigma * velocity[i]);
        }
        if (step_ != 0)
            correct(model, sample);
        previous_sample_ = sample;
        older_model_ = std::move(previous_model_);
        previous_model_ = std::move(model);
        predict(sample);
        ++step_;
    }

  private:
    static double lambda(double sigma) { return std::log1p(-sigma) - std::log(sigma); }

    void correct(const std::vector<float>& model, std::vector<float>& sample) const {
        const double from = sigmas_[step_ - 1];
        const double to = sigmas_[step_];
        const double h = lambda(to) - lambda(from);
        const double phi = std::expm1(-h);
        const double sample_scale = to / from;
        const double model_scale = -(1.0 - to) * phi;
        double rk = 1.0;
        double rho_old = 0.0;
        double rho_current = 0.5;
        if (step_ >= 2) {
            rk = (lambda(sigmas_[step_ - 2]) - lambda(from)) / h;
            const double phi2 = phi / -h - 1.0;
            const double b0 = phi2 / phi;
            const double b1 = 2.0 * (phi2 / -h - 0.5) / phi;
            rho_old = (b0 - b1) / (1.0 - rk);
            rho_current = b0 - rho_old;
        }
        for (std::size_t i = 0; i < sample.size(); ++i) {
            const double previous = previous_model_[i];
            double residual = rho_current * (model[i] - previous);
            if (step_ >= 2)
                residual += rho_old * ((older_model_[i] - previous) / rk);
            sample[i] = static_cast<float>(sample_scale * previous_sample_[i] +
                                           model_scale * (previous + residual));
        }
    }

    void predict(std::vector<float>& sample) const {
        const double from = sigmas_[step_];
        const double to = sigmas_[step_ + 1];
        if (to == 0.0) {
            sample = previous_model_;
            return;
        }
        const double h = lambda(to) - lambda(from);
        const double sample_scale = to / from;
        const double model_scale = -(1.0 - to) * std::expm1(-h);
        const double rk = step_ == 0 ? 1.0 : (lambda(sigmas_[step_ - 1]) - lambda(from)) / h;
        for (std::size_t i = 0; i < sample.size(); ++i) {
            const double previous = previous_model_[i];
            const double residual = step_ == 0 ? 0.0 : 0.5 * (older_model_[i] - previous) / rk;
            sample[i] =
                static_cast<float>(sample_scale * sample[i] + model_scale * (previous + residual));
        }
    }

    std::size_t step_{0};
    std::vector<float> sigmas_;
    std::vector<int> timesteps_;
    std::vector<float> older_model_;
    std::vector<float> previous_model_;
    std::vector<float> previous_sample_;
};

} // namespace trtmc::skyreels_v2
