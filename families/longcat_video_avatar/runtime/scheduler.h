/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/longcat_video_avatar/runtime/runtime_config.h"

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace trtmc::longcat_video_avatar {

struct DistillSchedule {
    std::vector<float> sigmas;    // length = num_steps + 1, sigmas.back() == 0.0f
    std::vector<float> timesteps; // length = num_steps
};

DistillSchedule build_distill_schedule(std::int32_t num_steps, const RuntimeConfig& cfg);

// Validate that the schedule's BF16-rounded timesteps are finite, positive, and strictly
// decreasing.
void validate_bf16_distill_schedule(std::int32_t num_steps, const RuntimeConfig& cfg);

// Return (lora_a_scale, lora_b_scale) for denoising step index.
std::pair<float, float> lora_mix_scales(std::int32_t step_index, const RuntimeConfig& cfg);

// FlowMatchEulerDiscreteScheduler step with LongCat velocity negation:
//   latents_noise += (sigma_cur - sigma_next) * dit_noise_pred_noise
// Only updates latent frames [1 .. num_latent_frames - 1]; frame 0 (cond_latent) is untouched.
void apply_euler_flow_step(std::vector<float>& latents, const float* dit_pred,
                           std::int32_t channels, std::int32_t num_latent_frames,
                           std::int32_t h_lat, std::int32_t w_lat, float sigma_cur,
                           float sigma_next);

// PyTorch CPU torch.Generator("cpu").manual_seed(seed) compatible MT19937 Box-Muller randn.
std::vector<float> torch_cpu_randn(std::size_t count, std::uint64_t seed);

} // namespace trtmc::longcat_video_avatar
