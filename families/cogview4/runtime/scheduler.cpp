/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Adapted from diffusers CogView4Pipeline and FlowMatchEulerDiscreteScheduler; see NOTICE.
#include "families/cogview4/runtime/scheduler.h"

#include <cfenv>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace trtmc::cogview4 {
namespace {

struct ScopedNearestRounding {
    int prev;
    ScopedNearestRounding() noexcept : prev(std::fegetround()) {
        if (prev != FE_TONEAREST)
            (void)std::fesetround(FE_TONEAREST);
    }
    ~ScopedNearestRounding() {
        if (prev != FE_TONEAREST)
            (void)std::fesetround(prev);
    }
};

} // namespace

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
    ScopedNearestRounding nearest_guard;
    if (num_steps < 1 || num_steps > config.num_train_timesteps) {
        throw std::invalid_argument("cogview4 num_steps must be in [1, num_train_timesteps]");
    }
    if (image_seq_len <= 0)
        throw std::invalid_argument("cogview4 image_seq_len must be positive");

    FlowMatchSchedule out;
    out.timesteps.resize(static_cast<std::size_t>(num_steps));
    out.sigmas.resize(static_cast<std::size_t>(num_steps) + 1u);

    const double t_max = static_cast<double>(config.num_train_timesteps);
    const float t_max_f32 = static_cast<float>(t_max);
    const double mu = std::sqrt(static_cast<double>(image_seq_len) /
                                static_cast<double>(config.base_image_seq_len)) *
                          config.max_shift +
                      config.base_shift;
    const float mu_f32 = static_cast<float>(mu);

    auto shift_sigma_f32 = [&](float t_val) -> float {
        volatile float s_f32 = t_val / t_max_f32;
        if (!std::isfinite(s_f32) || !(s_f32 > 0.0F && s_f32 <= 1.0F))
            throw std::invalid_argument("cogview4 derived sigma out of (0, 1]");
        volatile float inv_s = 1.0F / s_f32;
        volatile float inv_m1 = inv_s - 1.0F;
        volatile float denom = mu_f32 + inv_m1;
        volatile float shifted_f32 = (denom > 0.0F) ? (mu_f32 / denom) : 0.0F;
        const float res = shifted_f32;
        if (!std::isfinite(res) || !(res > 0.0F && res <= 1.0F))
            throw std::invalid_argument("cogview4 derived shifted sigma out of (0, 1] in float32");
        return res;
    };

    if (num_steps == 1) {
        const auto truncated = static_cast<std::int64_t>(t_max);
        const float t = static_cast<float>(truncated);
        out.timesteps[0] = t;
        out.sigmas[0] = shift_sigma_f32(t);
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
        const float shifted_f32 = shift_sigma_f32(t);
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

float round_to_bf16_rne(float v) noexcept {
    if (!std::isfinite(v))
        return v;
    std::uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(float));
    const std::uint32_t lsb = (bits >> 16) & 1u;
    const std::uint32_t rounded_top = (bits + 0x7FFFu + lsb) & 0xFFFF0000u;
    float out = 0.0F;
    std::memcpy(&out, &rounded_top, sizeof(float));
    return out;
}

bool is_bf16_representable(float v) noexcept {
    return std::isfinite(v) && std::isfinite(round_to_bf16_rne(v));
}

void apply_cfg_guidance(std::vector<float>& cond, const std::vector<float>& uncond,
                        double cfg_scale, DType compute_dtype) {
    if (cond.size() != uncond.size())
        throw std::invalid_argument("cogview4 CFG guidance size mismatch");
    const float gs_f32 = static_cast<float>(cfg_scale);
    if (!std::isfinite(gs_f32))
        throw std::invalid_argument("cogview4 CFG scale is not finite in float32");
    const bool use_bf16 = (compute_dtype == DType::kBFloat16);
    for (std::size_t i = 0; i < cond.size(); ++i) {
        if (!std::isfinite(cond[i]) || !std::isfinite(uncond[i]))
            throw std::runtime_error("cogview4 denoiser produced non-finite prediction");
        float guided = 0.0F;
        if (use_bf16) {
            // Match PyTorch CogView4Pipeline: uncond + guidance_scale * (cond - uncond) on BF16
            // tensors, falling back to double when an intermediate overflows.
            const float u = round_to_bf16_rne(uncond[i]);
            const float c = round_to_bf16_rne(cond[i]);
            const float diff = round_to_bf16_rne(c - u);
            const float scaled = round_to_bf16_rne(gs_f32 * diff);
            guided = round_to_bf16_rne(u + scaled);
            if (!std::isfinite(guided)) {
                const double wide = static_cast<double>(u) +
                                    cfg_scale * (static_cast<double>(c) - static_cast<double>(u));
                guided = round_to_bf16_rne(static_cast<float>(wide));
            }
        } else {
            volatile float diff = cond[i] - uncond[i];
            volatile float scaled = gs_f32 * diff;
            volatile float sum = uncond[i] + scaled;
            guided = sum;
            if (!std::isfinite(guided)) {
                const double wide =
                    static_cast<double>(uncond[i]) +
                    cfg_scale * (static_cast<double>(cond[i]) - static_cast<double>(uncond[i]));
                guided = static_cast<float>(wide);
            }
        }
        if (!std::isfinite(guided))
            throw std::runtime_error("cogview4 CFG guidance overflowed");
        cond[i] = guided;
    }
}

void apply_euler_step(std::vector<float>& latents, const std::vector<float>& velocity, float sigma,
                      float sigma_next, DType compute_dtype) {
    if (latents.size() != velocity.size())
        throw std::invalid_argument("cogview4 euler step size mismatch");
    volatile float dt_vol = sigma_next - sigma;
    const float dt_f32 = dt_vol;
    const bool use_bf16 = (compute_dtype == DType::kBFloat16);
    for (std::size_t i = 0; i < latents.size(); ++i) {
        if (!std::isfinite(velocity[i]))
            throw std::runtime_error("cogview4 denoiser produced non-finite velocity");
        float stored = 0.0F;
        if (use_bf16) {
            // Match Diffusers FlowMatchEulerDiscreteScheduler.step:
            // sample_f32 = sample.to(float32); delta_bf16 = dt_f32 * vel_bf16;
            // prev_sample = (sample_f32 + delta_bf16).to(bfloat16)
            const float vel_bf16 = round_to_bf16_rne(velocity[i]);
            const float delta_bf16 = round_to_bf16_rne(dt_f32 * vel_bf16);
            volatile float sum_f32 = latents[i] + delta_bf16;
            stored = round_to_bf16_rne(sum_f32);
        } else {
            volatile float prod_f32 = dt_f32 * velocity[i];
            volatile float sum_f32 = latents[i] + prod_f32;
            stored = sum_f32;
        }
        if (!std::isfinite(stored)) {
            throw std::runtime_error(
                "cogview4 euler step produced non-finite or overflowing latent");
        }
        latents[i] = stored;
    }
}

} // namespace trtmc::cogview4
