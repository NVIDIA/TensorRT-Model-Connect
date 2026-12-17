/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>
#include <vector>

namespace trtmc::moss_image {

std::vector<float> sigma_schedule(int64_t steps);
std::vector<float> time_sinusoid(float timestep);
std::vector<float> build_dit_rope(int64_t height, int64_t width, int64_t text_length);
void build_text_rope(int64_t start_pos, int64_t count, std::vector<float>& cos_half,
                     std::vector<float>& sin_half);
float guided_velocity(float positive, float negative, float scale);
float next_latent(float latent, float velocity, float sigma, float next_sigma);

} // namespace trtmc::moss_image
