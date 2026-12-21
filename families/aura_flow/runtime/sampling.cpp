/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/aura_flow/runtime/sampling.h"

#include <cmath>
#include <random>
#include <stdexcept>

namespace trtmc::aura_flow {

std::vector<float> flow_match_sigmas(int steps, double shift) {
    if (steps < 1 || steps > 1000 || !std::isfinite(shift) || shift <= 0.0)
        throw std::invalid_argument("invalid AuraFlow flow-matching schedule");

    // Diffusers first shifts the training sigmas, interpolates their endpoints,
    // then shifts the inference sigmas again.
    constexpr float kTrain = 1000.0F;
    const float base = 1.0F / kTrain;
    const auto shift32 = static_cast<float>(shift);
    const auto offset32 = static_cast<float>(shift - 1.0);
    const float sigma_min = shift32 * base / (1.0F + offset32 * base);
    const double stop = static_cast<double>(sigma_min) * kTrain;
    const double increment = steps > 1 ? (stop - kTrain) / static_cast<double>(steps - 1) : 0.0;
    std::vector<float> sigmas(static_cast<std::size_t>(steps) + 1);
    for (int i = 0; i < steps; ++i) {
        const double timestep = steps > 1 && i == steps - 1 ? stop : kTrain + i * increment;
        const double sigma = timestep / kTrain;
        sigmas[static_cast<std::size_t>(i)] =
            static_cast<float>(shift * sigma / (1.0 + (shift - 1.0) * sigma));
    }
    return sigmas;
}

std::vector<float> initial_noise(std::uint32_t seed, std::size_t size) {
    std::mt19937 generator(seed);
    std::normal_distribution<float> normal;
    std::vector<float> values(size);
    for (auto& value : values)
        value = normal(generator);
    return values;
}

void guide(std::vector<float>& positive, const std::vector<float>& negative, float guidance) {
    if (positive.size() != negative.size())
        throw std::invalid_argument("AuraFlow guidance requires matching noise shapes");
    for (std::size_t i = 0; i < positive.size(); ++i)
        positive[i] = negative[i] + guidance * (positive[i] - negative[i]);
}

void euler_step(std::vector<float>& latent, const std::vector<float>& velocity, float delta) {
    if (latent.size() != velocity.size())
        throw std::invalid_argument(
            "AuraFlow Euler step requires matching latent and noise shapes");
    for (std::size_t i = 0; i < latent.size(); ++i)
        latent[i] = latent[i] + delta * velocity[i];
}

} // namespace trtmc::aura_flow
