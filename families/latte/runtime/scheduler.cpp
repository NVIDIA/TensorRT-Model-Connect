/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/latte/runtime/scheduler.h"

#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace trtmc::latte {

std::array<float, 256> timestep_embedding(int timestep) {
    std::array<float, 256> result{};
    constexpr std::size_t half = result.size() / 2;
    for (std::size_t i = 0; i < half; ++i) {
        const float frequency = std::exp(-std::log(10000.0F) * static_cast<float>(i) / half);
        const float angle = static_cast<float>(timestep) * frequency;
        result[i] = std::cos(angle);
        result[i + half] = std::sin(angle);
    }
    return result;
}

DdimScheduler::DdimScheduler() {
    constexpr float start = 0.0001F;
    constexpr float end = 0.02F;
    const float stride = (end - start) / (kTrainingSteps - 1);
    double product = 1.0;
    for (int t = 0; t < kTrainingSteps; ++t) {
        const float beta =
            t < kTrainingSteps / 2 ? start + stride * t : end - stride * (kTrainingSteps - t - 1);
        product *= 1.0F - beta;
        alpha_products_[t] = static_cast<float>(product);
    }
}

std::vector<int> DdimScheduler::timesteps(int steps) {
    if (steps < 1 || steps > kTrainingSteps)
        throw std::invalid_argument("Latte num_steps must be in [1, 1000]");
    const int stride = kTrainingSteps / steps;
    std::vector<int> schedule(steps);
    for (int i = 0; i < steps; ++i)
        schedule[i] = (steps - 1 - i) * stride;
    return schedule;
}

void DdimScheduler::step(int timestep, int steps, Span<float> latents,
                         Span<const float> epsilon) const {
    if (steps < 1 || steps > kTrainingSteps || timestep < 0 || timestep >= kTrainingSteps ||
        latents.size() != epsilon.size())
        throw std::invalid_argument("invalid Latte DDIM step");
    const int previous = timestep - kTrainingSteps / steps;
    const float alpha = alpha_products_[timestep];
    const float next_alpha = previous < 0 ? 1.0F : alpha_products_[previous];
    const float predict_noise = std::sqrt(1.0F - alpha);
    const float predict_sample = std::sqrt(alpha);
    const float next_noise = std::sqrt(1.0F - next_alpha);
    const float next_sample = std::sqrt(next_alpha);
    for (std::size_t i = 0; i < latents.size(); ++i) {
        const float clean = (latents[i] - predict_noise * epsilon[i]) / predict_sample;
        const float value = next_sample * clean + next_noise * epsilon[i];
        if (!std::isfinite(value))
            throw std::runtime_error("Latte DDIM produced a non-finite latent");
        latents[i] = value;
    }
}

} // namespace trtmc::latte
