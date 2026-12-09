/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "trtmc/runtime/span.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace trtmc::llava_next {
struct GridSize {
    int32_t height;
    int32_t width;
};

struct ImageLayout {
    GridSize original;
    GridSize canvas;
    int32_t tile;
    int32_t feature_side;
    int32_t top;
    int32_t bottom;
    int32_t left;
    int32_t right;

    std::size_t tile_count() const;
    std::size_t feature_count() const;
};

ImageLayout image_layout(int32_t height, int32_t width, int32_t tile, int32_t patch,
                         Span<const GridSize> grids);
std::vector<std::vector<float>> preprocess_image(const ImageLayout& layout, Span<const float> rgb);
std::vector<float> pack_features(const ImageLayout& layout, Span<const float> tiles,
                                 Span<const float> newline);
} // namespace trtmc::llava_next
