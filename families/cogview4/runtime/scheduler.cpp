/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Adapted from diffusers CogView4Pipeline and FlowMatchEulerDiscreteScheduler; see NOTICE.
#include "families/cogview4/runtime/scheduler.h"

#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace trtmc::cogview4 {

std::uint64_t SplitMix64::next_u64() noexcept {
    std::uint64_t z = (state_ += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

double SplitMix64::next_open_unit() noexcept {
    constexpr double kScale = 1.0 / 4503599627370496.0; // 2^-52
    const std::uint64_t bits = next_u64() >> 12;
    return (static_cast<double>(bits) + 0.5) * kScale;
}

FlowMatchSchedule build_flow_match_schedule(std::int32_t num_steps, std::int32_t image_seq_len,
                                            const SchedulerRuntimeConfig& config) {
    if (num_steps < 1 || num_steps > config.num_train_timesteps) {
        throw std::invalid_argument("cogview4 num_steps must be in [1, num_train_timesteps]");
    }
    if (image_seq_len <= 0)
        throw std::invalid_argument("cogview4 image_seq_len must be positive");

    FlowMatchSchedule out;
    out.timesteps.resize(static_cast<std::size_t>(num_steps));
    out.sigmas.resize(static_cast<std::size_t>(num_steps) + 1u);

    const double t_max = static_cast<double>(config.num_train_timesteps);
    const double mu = std::sqrt(static_cast<double>(image_seq_len) /
                                static_cast<double>(config.base_image_seq_len)) *
                          config.max_shift +
                      config.base_shift;

    if (num_steps == 1) {
        const auto truncated = static_cast<std::int64_t>(t_max);
        const float t = static_cast<float>(truncated);
        out.timesteps[0] = t;
        const double s = static_cast<double>(t) / t_max;
        const double shifted = mu / (mu + (1.0 / s - 1.0));
        const float shifted_f32 = static_cast<float>(shifted);
        if (!std::isfinite(shifted_f32) || !(shifted_f32 > 0.0F && shifted_f32 <= 1.0F))
            throw std::invalid_argument("cogview4 derived shifted sigma out of (0, 1] in float32");
        out.sigmas[0] = shifted_f32;
        out.sigmas[1] = 0.0F;
        return out;
    }

    const double step = (1.0 - t_max) / static_cast<double>(num_steps - 1);
    for (std::int32_t i = 0; i < num_steps; ++i) {
        double raw = 1.0;
        if (i < num_steps - 1) {
            // Prevent FMA contraction so truncation matches NumPy linspace under
            // -ffp-contract=fast.
            volatile double delta = static_cast<double>(i) * step;
            raw = t_max + delta;
        }
        const auto truncated = static_cast<std::int64_t>(raw);
        const float t = static_cast<float>(truncated);
        if (i > 0 && t >= out.timesteps[static_cast<std::size_t>(i - 1)]) {
            throw std::invalid_argument(
                "cogview4 num_steps yields duplicate or non-decreasing timesteps");
        }
        out.timesteps[static_cast<std::size_t>(i)] = t;
        const double s = static_cast<double>(t) / t_max;
        if (!(s > 0.0 && s <= 1.0))
            throw std::invalid_argument("cogview4 derived sigma out of (0, 1]");
        const double shifted = mu / (mu + (1.0 / s - 1.0));
        const float shifted_f32 = static_cast<float>(shifted);
        if (!std::isfinite(shifted_f32) || !(shifted_f32 > 0.0F && shifted_f32 <= 1.0F)) {
            throw std::invalid_argument("cogview4 derived shifted sigma out of (0, 1] in float32");
        }
        if (i > 0 && shifted_f32 >= out.sigmas[static_cast<std::size_t>(i - 1)]) {
            throw std::invalid_argument(
                "cogview4 schedule yields non-strictly-decreasing float32 sigmas");
        }
        out.sigmas[static_cast<std::size_t>(i)] = shifted_f32;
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

bool is_bf16_representable(float v) noexcept {
    if (!std::isfinite(v))
        return false;
    std::uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(float));
    const std::uint32_t lsb = (bits >> 16) & 1u;
    const std::uint32_t rounded = bits + 0x7FFFu + lsb;
    return ((rounded >> 23) & 0xFFu) != 0xFFu;
}

void apply_euler_step(std::vector<float>& latents, const std::vector<float>& velocity, float sigma,
                      float sigma_next, DType compute_dtype) {
    if (latents.size() != velocity.size())
        throw std::invalid_argument("cogview4 euler step size mismatch");
    const double dt = static_cast<double>(sigma_next) - static_cast<double>(sigma);
    const bool check_bf16 = (compute_dtype == DType::kBFloat16);
    for (std::size_t i = 0; i < latents.size(); ++i) {
        if (!std::isfinite(velocity[i]))
            throw std::runtime_error("cogview4 denoiser produced non-finite velocity");
        const float next = static_cast<float>(static_cast<double>(latents[i]) +
                                              dt * static_cast<double>(velocity[i]));
        if (!std::isfinite(next) || (check_bf16 && !is_bf16_representable(next)))
            throw std::runtime_error(
                "cogview4 euler step produced non-finite or overflowing latent");
        latents[i] = next;
    }
}

} // namespace trtmc::cogview4
