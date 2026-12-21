/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstdint>
#include <vector>

namespace trtmc::deplot {

enum class Resample { kBilinear = 2, kBicubic = 3 };

struct PreprocessConfig {
    std::int32_t max_patches{2048}, patch_size{16};
    std::int32_t header_width{0}, header_height{0};
    std::vector<std::uint8_t> header;
};

struct ImageFeatures {
    std::vector<float> patches;
    std::vector<float> mask;
};

ImageFeatures preprocess(const float* image, std::int32_t height, std::int32_t width,
                         const PreprocessConfig& config);

} // namespace trtmc::deplot
