/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Adapted from diffusers FlowMatchEulerDiscreteScheduler; see NOTICE.
#include "families/glm_image/runtime/scheduler.h"

#include <cmath>
#include <limits>
#include <stdexcept>

namespace trtmc::glm_image {

std::uint64_t SplitMix64::next_u64() noexcept {
    std::uint64_t z = (state_ += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

double SplitMix64::next_open_unit() noexcept {
    // 52 random bits mapped strictly into (0, 1): ((bits + 0.5) * 2^-52).
    // Both endpoints (0.5 * 2^-52 and (2^52 - 0.5) * 2^-52) are exact in binary64, so this
    // never rounds to 0.0 or 1.0 (avoiding zero radius in Box-Muller).
    constexpr double kScale = 1.0 / 4503599627370496.0; // 2^-52
    const std::uint64_t bits = next_u64() >> 12;
    return (static_cast<double>(bits) + 0.5) * kScale;
}

FlowMatchSchedule build_flow_match_schedule(std::int32_t num_steps, std::int32_t image_seq_len,
                                            const SchedulerRuntimeConfig& config) {
    if (num_steps < 1 || num_steps >= config.num_train_timesteps) {
        throw std::invalid_argument("glm_image num_steps must be in [1, num_train_timesteps - 1]");
    }
    if (image_seq_len <= 0 || image_seq_len > config.max_image_seq_len)
        throw std::invalid_argument("glm_image image_seq_len out of range");

    FlowMatchSchedule out;
    out.timesteps.resize(static_cast<std::size_t>(num_steps));
    out.sigmas.resize(static_cast<std::size_t>(num_steps) + 1u);

    const double t_max = static_cast<double>(config.num_train_timesteps);
    const double step = (1.0 - t_max) / static_cast<double>(num_steps);
    const double mu = std::sqrt(static_cast<double>(image_seq_len) /
                                static_cast<double>(config.base_image_seq_len)) *
                          config.max_shift +
                      config.base_shift;

    for (std::int32_t i = 0; i < num_steps; ++i) {
        // Prevent FMA contraction so truncation matches NumPy linspace under -ffp-contract=fast.
        volatile double delta = static_cast<double>(i) * step;
        const auto truncated = static_cast<std::int64_t>(t_max + delta);
        const float t = static_cast<float>(truncated);
        if (i > 0 && t >= out.timesteps[static_cast<std::size_t>(i - 1)]) {
            throw std::invalid_argument(
                "glm_image num_steps yields duplicate or non-decreasing timesteps");
        }
        out.timesteps[static_cast<std::size_t>(i)] = t;
        const double s = static_cast<double>(t) / t_max;
        if (!(s > 0.0 && s <= 1.0))
            throw std::invalid_argument("glm_image derived sigma out of (0, 1]");
        const double shifted = mu / (mu + (1.0 / s - 1.0));
        if (!std::isfinite(shifted))
            throw std::invalid_argument("glm_image derived shifted sigma is non-finite");
        out.sigmas[static_cast<std::size_t>(i)] = static_cast<float>(shifted);
    }
    out.sigmas[static_cast<std::size_t>(num_steps)] = 0.0F;
    return out;
}

std::vector<float> sample_initial_latents(std::uint64_t seed, std::size_t count) {
    constexpr double kTwoPi = 6.283185307179586476925286766559;
    SplitMix64 rng(seed);
    std::vector<float> out(count);
    std::size_t i = 0;
    while (i < count) {
        const double u1 = rng.next_open_unit();
        const double u2 = rng.next_open_unit();
        const double radius = std::sqrt(-2.0 * std::log(u1));
        const double angle = kTwoPi * u2;
        out[i++] = static_cast<float>(radius * std::cos(angle));
        if (i < count)
            out[i++] = static_cast<float>(radius * std::sin(angle));
    }
    return out;
}

void apply_euler_step(std::vector<float>& latents, const std::vector<float>& velocity, float sigma,
                      float sigma_next) {
    if (latents.size() != velocity.size())
        throw std::invalid_argument("glm_image euler step size mismatch");
    const double dt = static_cast<double>(sigma_next) - static_cast<double>(sigma);
    for (std::size_t i = 0; i < latents.size(); ++i) {
        if (!std::isfinite(velocity[i]))
            throw std::runtime_error("glm_image denoiser produced non-finite velocity");
        latents[i] = static_cast<float>(static_cast<double>(latents[i]) +
                                        dt * static_cast<double>(velocity[i]));
    }
}

} // namespace trtmc::glm_image
