/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <cstdint>
#include <vector>

namespace trtmc::zoedepth {
std::vector<float> preprocess(const float* pixels, std::int32_t height, std::int32_t width);
std::vector<float> postprocess(const float* depth, std::int32_t height, std::int32_t width);
} // namespace trtmc::zoedepth
