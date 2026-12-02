/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/hunyuandit/runtime/scheduler.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace trtmc::hunyuandit {
namespace {

constexpr std::int32_t kTrainingSteps = 1000;
constexpr std::int32_t kOffset = 1;

std::array<double, kTrainingSteps> cumulative_alphas() {
    const double start = std::sqrt(0.00085);
    const double end = std::sqrt(0.03);
    std::array<double, kTrainingSteps> alphas{};
    double product = 1.0;
    for (std::int32_t i = 0; i < kTrainingSteps; ++i) {
        const double fraction = static_cast<double>(i) / (kTrainingSteps - 1);
        const double root_beta = start + fraction * (end - start);
        product *= 1.0 - root_beta * root_beta;
        alphas[i] = product;
    }
    return alphas;
}

} // namespace

std::vector<DdpmStep> make_schedule(std::int32_t num_steps) {
    if (num_steps < 1 || num_steps >= kTrainingSteps) {
        throw std::invalid_argument("HunyuanDiT requires between 1 and 999 inference steps");
    }

    const auto alphas = cumulative_alphas();
    const auto stride = kTrainingSteps / num_steps;
    std::vector<DdpmStep> steps;
    steps.reserve(num_steps);
    for (auto i = num_steps - 1; i >= 0; --i) {
        const auto timestep = i * stride + kOffset;
        const double alpha = alphas[timestep];
        const double previous = i == 0 ? 1.0 : alphas[timestep - stride];
        const double current = alpha / previous;
        const double current_beta = 1.0 - current;
        const double beta = 1.0 - alpha;
        const double previous_beta = 1.0 - previous;
        const double predicted_original_scale = std::sqrt(previous) * current_beta / beta;
        const double noisy_sample_scale = std::sqrt(current) * previous_beta / beta;
        const double variance = std::max(previous_beta * current_beta / beta, 1.0e-20);

        // The denoiser predicts velocity. Fold the x0 reconstruction into the posterior
        // coefficients and keep the schedule arithmetic wider than the engine activations.
        steps.push_back({
            timestep,
            static_cast<float>(predicted_original_scale * std::sqrt(alpha) + noisy_sample_scale),
            static_cast<float>(-predicted_original_scale * std::sqrt(beta)),
            static_cast<float>(std::sqrt(variance)),
        });
    }
    return steps;
}

} // namespace trtmc::hunyuandit
