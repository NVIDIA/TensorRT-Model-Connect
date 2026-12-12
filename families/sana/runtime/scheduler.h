/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>
namespace trtmc::sana {
class FlowDpmScheduler {
  public:
    explicit FlowDpmScheduler(int32_t steps) {
        if (steps <= 0 || steps > 1000)
            throw std::invalid_argument("sana steps must lie in [1,1000]");
        for (int32_t index = 0; index < steps; ++index) {
            const double base = (1.0 - 0.001) * (steps - index) / steps;
            const double sigma = 3 * base / (1 + 2 * base);
            sigmas_.push_back(static_cast<float>(sigma));
            timesteps_.push_back(static_cast<int32_t>(sigma * 1000));
        }
        sigmas_.push_back(0);
    }
    const std::vector<int32_t>& timesteps() const { return timesteps_; }
    void step(const std::vector<float>& flow, std::vector<float>& sample, size_t index) {
        if (index >= timesteps_.size() || index != next_ || flow.size() != sample.size() ||
            sample.empty() || (index > 0 && sample.size() != previous_.size()))
            throw std::invalid_argument("sana scheduler requires aligned sequential steps");
        const auto source = sigmas_[index], target = sigmas_[index + 1];
        std::vector<float> x0(sample.size());
        for (size_t item = 0; item < sample.size(); ++item)
            x0[item] = sample[item] - source * flow[item];
        if (target == 0) {
            sample = x0;
        } else {
            const float alpha = 1 - target;
            const auto lambda = [](float sigma) { return std::log(1 - sigma) - std::log(sigma); };
            const float h = lambda(target) - lambda(source);
            const float coefficient = alpha * (std::exp(-h) - 1);
            const float ratio = target / source;
            const float r0 = index == 0 ? 1 : (lambda(source) - lambda(sigmas_[index - 1])) / h;
            for (size_t item = 0; item < sample.size(); ++item) {
                const float derivative = index == 0 ? 0 : (x0[item] - previous_[item]) / r0;
                sample[item] =
                    ratio * sample[item] - coefficient * x0[item] - 0.5F * coefficient * derivative;
            }
        }
        previous_ = std::move(x0);
        ++next_;
    }

  private:
    std::vector<float> sigmas_, previous_;
    std::vector<int32_t> timesteps_;
    size_t next_{0};
};
} // namespace trtmc::sana
