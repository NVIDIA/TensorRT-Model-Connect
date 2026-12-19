/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/dit/runtime/scheduler.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace trtmc::dit {
namespace {

float checked_float_cast(double value, const char* context) {
    constexpr double kMaxFloat = static_cast<double>(std::numeric_limits<float>::max());
    if (!std::isfinite(value) || std::fabs(value) > kMaxFloat)
        throw std::runtime_error(std::string("DiT float32 overflow or non-finite value in ") +
                                 context);
    const float narrowed = static_cast<float>(value);
    if (!std::isfinite(narrowed))
        throw std::runtime_error(
            std::string("DiT float32 narrowing produced non-finite value in ") + context);
    return narrowed;
}

} // namespace

std::vector<std::int32_t> build_ddim_timesteps(const SchedulerParams& params,
                                               std::int32_t num_inference_steps) {
    if (num_inference_steps < 1 || num_inference_steps > params.num_train_timesteps)
        throw std::invalid_argument("DiT num_steps must lie in [1, num_train_timesteps]");
    if (params.timestep_spacing != TimestepSpacing::Leading)
        throw std::invalid_argument("DiT supports only DDIM timestep_spacing='leading'");

    const std::int32_t step_ratio = params.num_train_timesteps / num_inference_steps;
    if (step_ratio < 1)
        throw std::invalid_argument("DiT invalid DDIM leading step_ratio");

    std::vector<std::int32_t> timesteps;
    timesteps.reserve(static_cast<std::size_t>(num_inference_steps));
    for (std::int32_t idx = num_inference_steps - 1; idx >= 0; --idx) {
        const std::int64_t t =
            static_cast<std::int64_t>(idx) * static_cast<std::int64_t>(step_ratio) +
            static_cast<std::int64_t>(params.steps_offset);
        if (t < 0 || t >= static_cast<std::int64_t>(params.num_train_timesteps))
            throw std::invalid_argument("DiT DDIM timestep exceeds training range");
        timesteps.push_back(static_cast<std::int32_t>(t));
    }

    for (std::size_t i = 1; i < timesteps.size(); ++i) {
        if (timesteps[i] >= timesteps[i - 1])
            throw std::invalid_argument(
                "DiT num_steps produces duplicate or non-decreasing DDIM timesteps");
    }
    return timesteps;
}

float apply_cfg(float uncond_eps, float cond_eps, double guidance_scale) {
    if (!std::isfinite(uncond_eps) || !std::isfinite(cond_eps) || !std::isfinite(guidance_scale))
        throw std::runtime_error("DiT CFG received non-finite input");
    const double guided =
        static_cast<double>(uncond_eps) +
        guidance_scale * (static_cast<double>(cond_eps) - static_cast<double>(uncond_eps));
    return checked_float_cast(guided, "CFG");
}

void apply_ddim_step(const SchedulerParams& params, std::int32_t num_inference_steps,
                     std::int32_t timestep, const std::vector<float>& model_output,
                     std::vector<float>& sample) {
    if (sample.size() != model_output.size())
        throw std::invalid_argument("DiT DDIM sample and model_output sizes differ");
    if (num_inference_steps < 1 || num_inference_steps > params.num_train_timesteps)
        throw std::invalid_argument("DiT DDIM invalid num_inference_steps");
    if (timestep < 0 || static_cast<std::size_t>(timestep) >= params.alphas_cumprod.size())
        throw std::invalid_argument("DiT DDIM timestep out of bounds");

    const std::int32_t step_stride = params.num_train_timesteps / num_inference_steps;
    const std::int32_t prev_timestep = timestep - step_stride;

    const double alpha_prod_t = params.alphas_cumprod[static_cast<std::size_t>(timestep)];
    const double alpha_prod_t_prev =
        (prev_timestep >= 0) ? params.alphas_cumprod[static_cast<std::size_t>(prev_timestep)]
                             : (params.set_alpha_to_one ? 1.0 : params.alphas_cumprod[0]);
    const double beta_prod_t = std::max(0.0, 1.0 - alpha_prod_t);

    const double sqrt_alpha_t = std::sqrt(std::max(0.0, alpha_prod_t));
    const double sqrt_beta_t = std::sqrt(beta_prod_t);
    const double sqrt_alpha_prev = std::sqrt(std::max(0.0, alpha_prod_t_prev));
    const double sqrt_one_minus_alpha_prev = std::sqrt(std::max(0.0, 1.0 - alpha_prod_t_prev));

    for (std::size_t i = 0; i < sample.size(); ++i) {
        const double x_t = static_cast<double>(sample[i]);
        const double out = static_cast<double>(model_output[i]);
        if (!std::isfinite(x_t) || !std::isfinite(out))
            throw std::runtime_error("DiT DDIM step received non-finite latent or prediction");

        double pred_x0 = 0.0;
        double pred_eps = 0.0;
        if (params.prediction_type == PredictionType::Epsilon) {
            if (sqrt_alpha_t <= 0.0)
                throw std::runtime_error("DiT DDIM zero alpha_prod_t under epsilon prediction");
            pred_x0 = (x_t - sqrt_beta_t * out) / sqrt_alpha_t;
            pred_eps = out;
        } else if (params.prediction_type == PredictionType::Sample) {
            if (sqrt_beta_t <= 0.0)
                throw std::runtime_error("DiT DDIM zero beta_prod_t under sample prediction");
            pred_x0 = out;
            pred_eps = (x_t - sqrt_alpha_t * pred_x0) / sqrt_beta_t;
        } else {
            pred_x0 = sqrt_alpha_t * x_t - sqrt_beta_t * out;
            pred_eps = sqrt_alpha_t * out + sqrt_beta_t * x_t;
        }

        if (params.clip_sample) {
            pred_x0 = std::clamp(pred_x0, -params.clip_sample_range, params.clip_sample_range);
        }

        const double prev_x = sqrt_alpha_prev * pred_x0 + sqrt_one_minus_alpha_prev * pred_eps;
        sample[i] = checked_float_cast(prev_x, "DDIM step");
    }
}

} // namespace trtmc::dit
