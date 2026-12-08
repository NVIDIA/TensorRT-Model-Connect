/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/cogvideo/runtime/runtime_config.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace trtmc::cogvideo {

// Deterministic IEEE-754 round-to-nearest-even conversions matching PyTorch's
// float32 -> float16/bfloat16 -> float32 cast, independent of host FPU flags.
float round_to_fp16(float value) noexcept;
float round_to_bf16(float value) noexcept;
float quantize_scalar(float value, Precision precision) noexcept;
void quantize_buffer(std::vector<float>& values, Precision precision) noexcept;

// Sinusoidal timestep embedding: get_timestep_embedding(..., flip_sin_to_cos=True,
// downscale_freq_shift=0, max_period=10000).
std::vector<float> timestep_embedding(std::int32_t timestep, std::int32_t inner_dim);

// Dynamic CFG multiplier from CogVideoXPipeline.__call__.
double dynamic_cfg_scale(double guidance_scale, std::int32_t num_inference_steps,
                         std::int32_t timestep);

// Exact CogVideoXDDIMScheduler (scaled_linear betas, SNR shift, zero terminal SNR,
// trailing timesteps, v_prediction, set_alpha_to_one=true).
class CogVideoXDDIMScheduler {
  public:
    CogVideoXDDIMScheduler(std::int32_t num_train_timesteps, double beta_start, double beta_end,
                           double snr_shift_scale);

    const std::vector<double>& alphas_cumprod() const noexcept { return alphas_cumprod_; }

    std::vector<std::int32_t> trailing_timesteps(std::int32_t num_inference_steps) const;

    void step_v_prediction(const float* model_output, std::int32_t timestep,
                           std::int32_t num_inference_steps, float* sample, std::size_t count,
                           Precision output_precision) const;

  private:
    std::int32_t num_train_timesteps_{1000};
    std::vector<double> alphas_cumprod_;
};

} // namespace trtmc::cogvideo
