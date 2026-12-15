/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <array>
#include <vector>

namespace trtmc::allegro {

struct EulerStep {
    float timestep;
    float sigma;
    float sigma_down;
    float sigma_up;
};

std::vector<EulerStep> euler_schedule(int count);
std::array<float, 256> timestep_embedding(float timestep);
float euler_update(float sample, float epsilon, float noise, const EulerStep& step);
float round_to_bf16(float value) noexcept;
float blend_weight(int offset, int tile_index, int tile_count, int tile_size, int overlap) noexcept;

} // namespace trtmc::allegro
