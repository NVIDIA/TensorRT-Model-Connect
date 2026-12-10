/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>
#include <vector>

namespace trtmc::lumina {

float round_bf16(float value);
std::vector<float> sigma_schedule(int64_t steps);
float next_latent(float latent, float velocity, float sigma, float next_sigma);
float guided_velocity(float positive, float negative, float factor);

} // namespace trtmc::lumina
