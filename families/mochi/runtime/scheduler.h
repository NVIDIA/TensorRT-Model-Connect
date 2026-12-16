/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <vector>

namespace trtmc::mochi {

// Mochi's inverted linear-quadratic schedule, including the final sigma of one.
std::vector<float> flow_sigmas(int steps);
float bf16_round(float value) noexcept;
float guided_prediction(float conditional, float unconditional, float scale) noexcept;
float flow_step(float sample, float prediction, float delta);

} // namespace trtmc::mochi
