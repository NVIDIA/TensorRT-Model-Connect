/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/kandinsky6/runtime/piflow_scheduler.h"

#include "families/kandinsky6/runtime/json_utils.h"

#include <algorithm>
#include <cfenv>
#include <cmath>
#include <stdexcept>

namespace trtmc::kandinsky6 {
namespace {

struct ScopedRoundNearest {
    int prev;
    ScopedRoundNearest() noexcept : prev(std::fegetround()) {
        if (prev != FE_TONEAREST)
            (void)std::fesetround(FE_TONEAREST);
    }
    ~ScopedRoundNearest() noexcept {
        if (prev != FE_TONEAREST)
            (void)std::fesetround(prev);
    }
};

float shift_timestep(float raw_t, float shift) noexcept {
    return (shift * raw_t) / (1.0F + (shift - 1.0F) * raw_t);
}

float unwarp_timestep(float sigma_t, float shift) noexcept {
    return sigma_t / (shift + (1.0F - shift) * sigma_t);
}

std::int64_t round_ties_to_even(double x) noexcept {
    const double fl = std::floor(x);
    const double frac = x - fl;
    if (frac < 0.5)
        return static_cast<std::int64_t>(fl);
    if (frac > 0.5)
        return static_cast<std::int64_t>(fl) + 1;
    const auto base = static_cast<std::int64_t>(fl);
    return (base % 2 == 0) ? base : (base + 1);
}

} // namespace

PiflowScheduler::PiflowScheduler(std::int32_t num_train_timesteps, float shift, std::int32_t n_grid,
                                 float eps, float final_step_size_scale,
                                 std::int32_t num_policy_substeps)
    : num_train_timesteps_(num_train_timesteps), shift_(shift), n_grid_(n_grid), eps_(eps),
      final_step_size_scale_(final_step_size_scale), num_policy_substeps_(num_policy_substeps) {
    if (num_train_timesteps_ < 1 || num_train_timesteps_ > 100000 || n_grid_ < 2 || n_grid_ > 64 ||
        num_policy_substeps_ < 1 || num_policy_substeps_ > 4096)
        throw std::invalid_argument("Invalid PiflowScheduler integer parameter");
    if (!std::isfinite(shift_) || !(shift_ >= 0.5F && shift_ <= 1000.0F) ||
        !std::isfinite(1.0F / shift_) || !std::isfinite(eps_) ||
        !(eps_ >= 1.0e-6F && eps_ <= 0.5F) || !std::isfinite(1.0F / eps_) ||
        !std::isfinite(final_step_size_scale_) ||
        !(final_step_size_scale_ >= 1.0e-6F && final_step_size_scale_ <= 1.0F)) {
        throw std::invalid_argument("Invalid PiflowScheduler float parameter");
    }
    // Validate 1-step schedule at construction so unstable shift/scale/eps combos fail early.
    (void)make_schedule(1);
}

PiflowSchedule PiflowScheduler::make_schedule(std::int32_t num_inference_steps) const {
    if (num_inference_steps < 1 || num_inference_steps > 1000)
        throw std::invalid_argument("num_inference_steps must be in [1, 1000]");
    ScopedRoundNearest rm_guard;
    const float denom = (static_cast<float>(num_inference_steps - 1)) + final_step_size_scale_;
    if (!(denom > 0.0F) || !std::isfinite(1.0F / denom))
        throw std::invalid_argument("Non-positive or overflowing PiFlow schedule denominator");
    const float segment = 1.0F / denom;

    PiflowSchedule sched;
    sched.raw_timesteps.resize(static_cast<std::size_t>(num_inference_steps));
    sched.sigmas.resize(static_cast<std::size_t>(num_inference_steps) + 1U, 0.0F);
    sched.timesteps.resize(static_cast<std::size_t>(num_inference_steps));

    for (std::int32_t i = 0; i < num_inference_steps; ++i) {
        const auto idx = static_cast<std::size_t>(i);
        const float raw_cur = (i == 0) ? 1.0F : (1.0F - static_cast<float>(i) * segment);
        const float sigma = shift_timestep(raw_cur, shift_);
        const float ts = sigma * static_cast<float>(num_train_timesteps_);
        const float unwarped = unwarp_timestep(sigma, shift_);
        if (!std::isfinite(raw_cur) || !(raw_cur > eps_) || !std::isfinite(sigma) ||
            !(sigma > 0.0F && sigma <= 1.0F) || !std::isfinite(ts) ||
            ts > static_cast<float>(num_train_timesteps_) || !std::isfinite(unwarped)) {
            throw std::invalid_argument("PiFlow schedule produced non-finite or collapsed step");
        }
        if (i > 0 && !(raw_cur < sched.raw_timesteps[idx - 1U] && sigma < sched.sigmas[idx - 1U]))
            throw std::invalid_argument("PiFlow schedule is not strictly decreasing in FP32");
        sched.raw_timesteps[idx] = raw_cur;
        sched.sigmas[idx] = sigma;
        sched.timesteps[idx] = ts;
    }
    return sched;
}

void PiflowScheduler::step_bf16(const float* model_output, std::uint16_t* sample_bf16,
                                std::size_t num_tokens, std::size_t channels,
                                const PiflowSchedule& schedule, std::int32_t step_index) const {
    if (model_output == nullptr || sample_bf16 == nullptr)
        throw std::invalid_argument("PiflowScheduler::step_bf16 received null pointer");
    const std::size_t n_u = schedule.timesteps.size();
    if (n_u == 0 || n_u > 1000U || schedule.raw_timesteps.size() != n_u ||
        schedule.sigmas.size() != n_u + 1U) {
        throw std::invalid_argument("Malformed PiflowSchedule vector lengths");
    }
    const auto n_steps = static_cast<std::int32_t>(n_u);
    if (step_index < 0 || step_index >= n_steps)
        throw std::out_of_range("PiflowScheduler step_index out of range");

    const auto step_u = static_cast<std::size_t>(step_index);
    const float raw_src_sched = schedule.raw_timesteps[step_u];
    const float raw_dst_sched =
        (step_index + 1 < n_steps) ? schedule.raw_timesteps[step_u + 1U] : eps_;
    const float sigma_src = schedule.sigmas[step_u];
    if (!std::isfinite(raw_src_sched) || !std::isfinite(raw_dst_sched) ||
        !std::isfinite(sigma_src) || !(raw_dst_sched >= eps_ && raw_src_sched <= 1.0F) ||
        !(raw_src_sched > raw_dst_sched) || !(sigma_src > 0.0F && sigma_src <= 1.0F)) {
        throw std::invalid_argument("Malformed PiflowSchedule timestep or sigma values");
    }
    // Evaluate interval geometry, substep count, and interpolation in IEEE round-to-nearest-even
    // FP32 matching `DXPolicy` / `policy_rollout_fm`, independent of caller FPU rounding mode.
    ScopedRoundNearest rm_guard;

    const float segment_arg = raw_src_sched - raw_dst_sched;
    const float policy_raw_src = unwarp_timestep(sigma_src, shift_);
    if (!std::isfinite(policy_raw_src))
        throw std::invalid_argument("Non-finite unwarped timestep in PiflowScheduler::step_bf16");
    const float policy_raw_dst = std::max(0.0F, policy_raw_src - segment_arg);
    const float policy_seg = std::max(eps_, policy_raw_src - policy_raw_dst);

    const float delta_raw = raw_src_sched - raw_dst_sched;
    const float scaled_substeps_f32 = delta_raw * static_cast<float>(num_policy_substeps_);
    if (!std::isfinite(scaled_substeps_f32) || scaled_substeps_f32 < 0.0F ||
        scaled_substeps_f32 > static_cast<float>(num_policy_substeps_)) {
        throw std::invalid_argument("Out-of-range PiFlow substep count");
    }
    const std::int64_t raw_substeps = round_ties_to_even(static_cast<double>(scaled_substeps_f32));
    const std::int32_t num_substeps =
        static_cast<std::int32_t>(std::clamp<std::int64_t>(raw_substeps, 1, num_policy_substeps_));
    const float substep_size = delta_raw / static_cast<float>(num_substeps);

    const auto grid_u = static_cast<std::size_t>(n_grid_);
    const std::size_t total = num_tokens * channels;

    // Precompute the per-substep interpolation weights once for the whole tensor:
    //   `denoising_output_x_0[g] = x_t_src - sigma_src * v[g]`
    //   `x_0(s) = w0(s) * denoising_output_x_0[t0] + w1(s) * denoising_output_x_0[t1]`
    //   `velocity(s) = (x_t(s) - x_0(s)) / max(sigma_t(s), eps_)`
    //   `x_t(s+1) = x_t(s) + velocity(s) * (sigma_t_minus(s) - sigma_t(s))`
    // Evaluating the per-substep loop in FP32 per element matches `DXPolicy` operation order.
    struct SubstepParams {
        std::size_t g0;
        std::size_t g1;
        float w0;
        float w1;
        float denom_sigma;
        float d_sigma;
    };
    std::vector<SubstepParams> substeps(static_cast<std::size_t>(num_substeps));
    std::vector<std::uint8_t> grid_used(grid_u, 0U);
    float raw_t = raw_src_sched;
    float sigma_t = sigma_src;
    for (std::int32_t s = 0; s < num_substeps; ++s) {
        const float unwarped = unwarp_timestep(sigma_t, shift_);
        const float rel = std::clamp((unwarped - policy_raw_dst) / policy_seg, 0.0F, 1.0F) *
                          static_cast<float>(n_grid_ - 1);
        const auto g0 = static_cast<std::int32_t>(
            std::clamp(std::floor(rel), 0.0F, static_cast<float>(n_grid_ - 2)));
        const std::int32_t g1 = g0 + 1;
        const float w0 = static_cast<float>(g1) - rel;
        const float w1 = rel - static_cast<float>(g0);
        if (w0 != 0.0F)
            grid_used[static_cast<std::size_t>(g0)] = 1U;
        if (w1 != 0.0F)
            grid_used[static_cast<std::size_t>(g1)] = 1U;
        const float denom_sigma = std::max(sigma_t, eps_);

        const float raw_minus = std::max(0.0F, raw_t - substep_size);
        const float sigma_minus = shift_timestep(raw_minus, shift_);
        const float d_sigma = sigma_minus - sigma_t;

        substeps[static_cast<std::size_t>(s)] = SubstepParams{static_cast<std::size_t>(g0),
                                                              static_cast<std::size_t>(g1),
                                                              w0,
                                                              w1,
                                                              denom_sigma,
                                                              d_sigma};
        raw_t = raw_minus;
        sigma_t = sigma_minus;
    }

    std::vector<float> x0_grid(grid_u);
    for (std::size_t tok = 0; tok < num_tokens; ++tok) {
        const float* out_row = model_output + tok * (grid_u * channels);
        std::uint16_t* samp_row = sample_bf16 + tok * channels;
        for (std::size_t c = 0; c < channels; ++c) {
            const float x_src = bf16_to_float(samp_row[c]);
            for (std::size_t g = 0; g < grid_u; ++g) {
                const float v = out_row[g * channels + c];
                if (!std::isfinite(v))
                    throw std::runtime_error("Non-finite DiT velocity in PiFlow step");
                x0_grid[g] = grid_used[g] ? (x_src - sigma_src * v) : 0.0F;
            }
            float x_t = x_src;
            for (const auto& sp : substeps) {
                const float term0 = sp.w0 == 0.0F ? 0.0F : (sp.w0 * x0_grid[sp.g0]);
                const float term1 = sp.w1 == 0.0F ? 0.0F : (sp.w1 * x0_grid[sp.g1]);
                const float x_0 = term0 + term1;
                const float vel = (x_t - x_0) / sp.denom_sigma;
                x_t = x_t + vel * sp.d_sigma;
            }
            if (!std::isfinite(x_t))
                throw std::runtime_error("Non-finite latent after PiFlow rollout");
            const std::uint16_t out_bf16 = float_to_bf16(x_t);
            if (!std::isfinite(bf16_to_float(out_bf16)))
                throw std::runtime_error("BF16 overflow in latent after PiFlow rollout");
            samp_row[c] = out_bf16;
        }
    }
    (void)total;
}

} // namespace trtmc::kandinsky6
