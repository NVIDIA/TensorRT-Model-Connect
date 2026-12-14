/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "trtmc/internal/image.h"

#include <array>
#include <cstdint>
#include <vector>

namespace trtmc::nougat {

// Nougat's crop, aspect-preserving resize and centered page canvas.
struct PreprocessConfig {
    std::int32_t height{896};
    std::int32_t width{672};
    double rescale_factor{1.0 / 255.0};
    std::array<float, 3> image_mean{0.485F, 0.456F, 0.406F};
    std::array<float, 3> image_std{0.229F, 0.224F, 0.225F};
};

// Average one nonempty 8-bit block with Pillow's fixed-point rounding.
std::uint8_t reduce_channel(std::uint64_t sum, std::uint64_t count);

// pixel_values [3, height, width]: float32(u8 * rescale_factor in double),
// then (value - mean) / std in float32, exactly as the reference computes it.
std::vector<float> preprocess(const internal::ImageView& image, const PreprocessConfig& config);

} // namespace trtmc::nougat
