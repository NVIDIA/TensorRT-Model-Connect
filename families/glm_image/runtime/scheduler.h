/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/glm_image/runtime/runtime_config.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace trtmc::glm_image {

// Deterministic SplitMix64 generator (also shared by AR sampling).
class SplitMix64 {
  public:
    explicit SplitMix64(std::uint64_t seed) noexcept : state_(seed) {}
    std::uint64_t next_u64() noexcept;
    // Uniform double in (0, 1); never returns 0.0 so log(u) cannot trap.
    double next_open_unit() noexcept;

  private:
    std::uint64_t state_;
};

struct FlowMatchSchedule {
    std::vector<float> timesteps; // length == num_steps
    std::vector<float> sigmas;    // length == num_steps + 1, sigmas.back() == 0.0f
};

// Matches GlmImagePipeline + FlowMatchEulerDiscreteScheduler (linear dynamic time shift).
FlowMatchSchedule build_flow_match_schedule(std::int32_t num_steps, std::int32_t image_seq_len,
                                            const SchedulerRuntimeConfig& config);

// Generates standard normal float32 initial latents using SplitMix64 + Box-Muller.
std::vector<float> sample_initial_latents(std::uint64_t seed, std::size_t count);

// In-place Euler update: latents[i] += (sigma_next - sigma) * velocity[i].
void apply_euler_step(std::vector<float>& latents, const std::vector<float>& velocity, float sigma,
                      float sigma_next);

} // namespace trtmc::glm_image
