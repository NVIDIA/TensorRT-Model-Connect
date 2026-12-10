/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace trtmc::kandinsky6 {

struct PiflowSchedule {
    std::vector<float> raw_timesteps;
    std::vector<float> sigmas;
    std::vector<float> timesteps;
};

class PiflowScheduler {
  public:
    PiflowScheduler(std::int32_t num_train_timesteps, float shift, std::int32_t n_grid, float eps,
                    float final_step_size_scale, std::int32_t num_policy_substeps);

    PiflowSchedule make_schedule(std::int32_t num_inference_steps) const;

    // Advance one PiFlow step on BF16-stored `sample` (`[num_tokens, channels]`) given
    // FP32 `model_output` (`[num_tokens, channels * n_grid]`). Matches `diffusers==0.42.1`
    // `PiflowScheduler.step` in FP32 and rounds back to BF16.
    void step_bf16(const float* model_output, std::uint16_t* sample_bf16, std::size_t num_tokens,
                   std::size_t channels, const PiflowSchedule& schedule,
                   std::int32_t step_index) const;

  private:
    std::int32_t num_train_timesteps_;
    float shift_;
    std::int32_t n_grid_;
    float eps_;
    float final_step_size_scale_;
    std::int32_t num_policy_substeps_;
};

} // namespace trtmc::kandinsky6
