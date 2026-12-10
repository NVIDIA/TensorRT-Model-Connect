/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>
#include <vector>

namespace trtmc::pp_lcnet {

constexpr std::int64_t kCropSize = 224;
std::vector<float> preprocess(const float* rgb, std::uint32_t height, std::uint32_t width);

} // namespace trtmc::pp_lcnet
