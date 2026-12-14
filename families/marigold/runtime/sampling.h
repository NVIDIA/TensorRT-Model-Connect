/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cmath>

namespace trtmc::marigold {

struct DdimCoefficients {
    double sample;
    double velocity;
};

inline DdimCoefficients ddim_coefficients(double alpha, double previous_alpha) {
    const auto sqrt_alpha = std::sqrt(alpha);
    const auto sqrt_beta = std::sqrt(1.0 - alpha);
    const auto sqrt_previous_alpha = std::sqrt(previous_alpha);
    const auto sqrt_previous_beta = std::sqrt(1.0 - previous_alpha);
    // Deterministic velocity-prediction DDIM. The rotation remains finite at alpha=0.
    return {
        sqrt_previous_alpha * sqrt_alpha + sqrt_previous_beta * sqrt_beta,
        sqrt_previous_beta * sqrt_alpha - sqrt_previous_alpha * sqrt_beta,
    };
}

inline float ddim_update(float sample, float velocity, DdimCoefficients weights) {
    return static_cast<float>(std::fma(weights.sample, sample, weights.velocity * velocity));
}

} // namespace trtmc::marigold
