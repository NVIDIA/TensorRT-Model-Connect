/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/dit/runtime/config_loader.h"

#include <cstdint>
#include <vector>

namespace trtmc::dit {

std::vector<std::int32_t> build_ddim_timesteps(const SchedulerParams& params,
                                               std::int32_t num_inference_steps);

void apply_ddim_step(const SchedulerParams& params, std::int32_t num_inference_steps,
                     std::int32_t timestep, const std::vector<float>& model_output,
                     std::vector<float>& sample);

float apply_cfg(float uncond_eps, float cond_eps, double guidance_scale);

} // namespace trtmc::dit
