/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/cogview4/runtime/runtime_config.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace trtmc::cogview4 {

class SplitMix64 {
  public:
    explicit SplitMix64(std::uint64_t seed) noexcept : state_(seed) {}
    std::uint64_t next_u64() noexcept;
    double next_open_unit() noexcept;

  private:
    std::uint64_t state_;
};

struct FlowMatchSchedule {
    std::vector<float> timesteps; // length == num_steps (unshifted, passed to DiT)
    std::vector<float> sigmas;    // length == num_steps + 1 (linearly shifted, sigmas.back() == 0)
};

// Matches CogView4Pipeline + FlowMatchEulerDiscreteScheduler (linear dynamic time shift).
FlowMatchSchedule build_flow_match_schedule(std::int32_t num_steps, std::int32_t image_seq_len,
                                            const SchedulerRuntimeConfig& config);

std::vector<float> sample_initial_latents(std::uint64_t seed, std::size_t count);

// Returns true iff v is finite in IEEE binary32 and remains finite after round-to-nearest-even BF16
// cast.
bool is_bf16_representable(float v) noexcept;
float round_to_bf16_rne(float v) noexcept;

void apply_cfg_guidance(std::vector<float>& cond, const std::vector<float>& uncond,
                        double cfg_scale, DType compute_dtype = DType::kBFloat16);

void apply_euler_step(std::vector<float>& latents, const std::vector<float>& velocity, float sigma,
                      float sigma_next, DType compute_dtype = DType::kBFloat16);

} // namespace trtmc::cogview4
