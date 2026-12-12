/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace trtmc::clvp {
class DdimUpdate {
  public:
    DdimUpdate(double alpha, double previous_alpha, std::size_t reverse_index, std::size_t steps)
        : sqrt_alpha_(std::sqrt(alpha)), sqrt_noise_(std::sqrt(1 - alpha)),
          sqrt_previous_(std::sqrt(previous_alpha)),
          sqrt_previous_noise_(std::sqrt(1 - previous_alpha)),
          guidance_(2.0 * static_cast<double>(reverse_index + 1) / static_cast<double>(steps)) {}

    float operator()(float noisy, float conditioned, float unconditional) const {
        // TorToiSe ramps the guidance by the spaced reverse index. After
        // clipping the prediction, recover epsilon from the clipped value.
        const auto guided = (1 + guidance_) * conditioned - guidance_ * unconditional;
        const auto clean = std::clamp((noisy - sqrt_noise_ * guided) / sqrt_alpha_, -1.0, 1.0);
        const auto epsilon = (noisy - sqrt_alpha_ * clean) / sqrt_noise_;
        return static_cast<float>(sqrt_previous_ * clean + sqrt_previous_noise_ * epsilon);
    }

  private:
    double sqrt_alpha_, sqrt_noise_, sqrt_previous_, sqrt_previous_noise_, guidance_;
};
} // namespace trtmc::clvp
