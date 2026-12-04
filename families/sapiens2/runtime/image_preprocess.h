/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <array>
#include <vector>
namespace trtmc::sapiens2 {
struct Crop {
    float center_x, center_y, width, height;
    bool bilinear;
};
Crop crop_geometry(const std::array<float, 4>& region);
std::vector<float> preprocess_image(const float* pixels, int height, int width, const Crop& crop,
                                    const std::array<float, 3>& mean,
                                    const std::array<float, 3>& std);
} // namespace trtmc::sapiens2
