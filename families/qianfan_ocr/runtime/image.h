/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "trtmc/internal/image.h"

#include <array>
#include <cstdint>
#include <vector>

namespace trtmc::qianfan_ocr {

struct ImageConfig {
    int image_size{};
    int patch_size{};
    int tokens_per_tile{};
    int min_tiles{};
    int max_tiles{};
    std::array<float, 3> mean{};
    std::array<float, 3> std{};
};

struct TileGrid {
    int columns{1};
    int rows{1};

    int cells() const { return columns * rows; }
    int tiles() const { return cells() + (cells() > 1); }
};

TileGrid tile_grid(int height, int width, const ImageConfig& config);

// Tiles are row-major followed by the optional thumbnail. Within a tile the
// patches are row-major and each patch is flattened in channel-first order.
std::vector<float> preprocess_image(const internal::ImageView& image, const ImageConfig& config,
                                    TileGrid grid);

} // namespace trtmc::qianfan_ocr
