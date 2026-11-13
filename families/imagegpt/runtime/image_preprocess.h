/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <array>
#include <cstdint>
#include <vector>

namespace trtmc {
struct ImagegptPreprocessConfig {
    std::int32_t image_size{32};
    std::vector<std::array<double, 3>> clusters;
};
std::vector<std::int32_t> preprocess_imagegpt_image(const float* pixels, std::int32_t height,
                                                    std::int32_t width,
                                                    const ImagegptPreprocessConfig& config);
} // namespace trtmc
