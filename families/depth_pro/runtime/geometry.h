/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "trtmc/internal/perception.h"

#include <cstdint>
#include <vector>

namespace trtmc::depth_pro {

inline constexpr int kInputSide = 1536;

std::vector<float> prepare_image(internal::ImageView image, int side);
internal::MetricGeometryResult metric_geometry(const float* inverse_depth, int side,
                                               float fov_degrees, std::uint32_t height,
                                               std::uint32_t width);

} // namespace trtmc::depth_pro
