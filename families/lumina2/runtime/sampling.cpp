/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/lumina2/runtime/sampling.h"

#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>

namespace trtmc::lumina2 {

std::vector<float> flow_match_sigmas(int steps, double shift) {
    if (steps < 1 || steps > 1000 || !std::isfinite(shift) || shift <= 0.0)
        throw std::invalid_argument("invalid Lumina 2 flow-matching schedule");
    std::vector<float> sigmas(static_cast<std::size_t>(steps) + 1);
    for (int i = 0; i < steps; ++i) {
        const double sigma = static_cast<double>(steps - i) / steps;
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

void guide(std::vector<float>& positive, const std::vector<float>& negative, float guidance,
           std::size_t width) {
    if (positive.size() != negative.size() || width == 0 || positive.size() % width != 0)
        throw std::invalid_argument("Lumina 2 guidance requires matching NCHW shapes");
    std::vector<double> guided(width);
    for (std::size_t row = 0; row < positive.size(); row += width) {
        double conditional_norm_sq = 0.0;
        double guided_norm_sq = 0.0;
        for (std::size_t i = 0; i < width; ++i) {
            const double cond = positive[row + i];
            const double uncond = negative[row + i];
            guided[i] = uncond + guidance * (cond - uncond);
            conditional_norm_sq += cond * cond;
            guided_norm_sq += guided[i] * guided[i];
        }
        if (!std::isfinite(conditional_norm_sq) || !std::isfinite(guided_norm_sq))
            throw std::runtime_error("Lumina 2 guidance requires finite predictions");
        // A cancelled guidance row has no direction. Keep its conditional prediction.
        if (guided_norm_sq == 0.0)
            continue;
        const double factor = std::sqrt(conditional_norm_sq / guided_norm_sq);
        for (std::size_t i = 0; i < width; ++i) {
            const double value = guided[i] * factor;
            if (std::abs(value) > std::numeric_limits<float>::max())
                throw std::runtime_error("Lumina 2 guided prediction exceeds the latent dtype");
            positive[row + i] = static_cast<float>(value);
        }
    }
}

void euler_step(std::vector<float>& latent, const std::vector<float>& velocity, float delta) {
    if (latent.size() != velocity.size())
        throw std::invalid_argument(
            "Lumina 2 Euler step requires matching latent and noise shapes");
    for (std::size_t i = 0; i < latent.size(); ++i) {
        latent[i] = latent[i] + delta * velocity[i];
        if (!std::isfinite(latent[i]))
            throw std::runtime_error("Lumina 2 Euler step produced a non-finite latent");
    }
}

} // namespace trtmc::lumina2
