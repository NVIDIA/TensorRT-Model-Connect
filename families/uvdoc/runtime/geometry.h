/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once
#include "trtmc/internal/image.h"

#include <vector>
namespace trtmc::uvdoc {
std::vector<float> rgb_pixels(const internal::ImageView& image);
std::vector<float> predictor_input(const std::vector<float>& rgb, int32_t height, int32_t width);
std::vector<float> rectify(const std::vector<float>& rgb, int32_t height, int32_t width,
                           const std::vector<float>& mesh, int32_t grid_height, int32_t grid_width);
} // namespace trtmc::uvdoc
