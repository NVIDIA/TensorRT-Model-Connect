/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <array>
#include <cstdint>
#include <vector>

namespace trtmc::mllama {

struct ImageProcessing {
    std::int32_t tile_size{560};
    std::int32_t max_image_tiles{4};
    double rescale_factor{1.0 / 255.0};
    std::array<float, 3> mean{0.0F, 0.0F, 0.0F};
    std::array<float, 3> std{1.0F, 1.0F, 1.0F};
};

// The tile grid (rows x columns) and the resized image size the reference
// MllamaImageProcessor chooses for an image (get_optimal_tiled_canvas and
// get_image_size_fit_to_canvas).
struct TileLayout {
    std::int32_t tile_rows{0};
    std::int32_t tile_columns{0};
    std::int32_t resized_height{0};
    std::int32_t resized_width{0};
};
TileLayout tile_layout(std::int32_t height, std::int32_t width, const ImageProcessing& config);

// Pillow 13's bilinear resize of 8-bit interleaved RGB, reproduced coefficient
// for coefficient (two separable passes in Pillow 13's order, 22-bit fixed
// point, 8-bit rounding after each pass): the reference resamples with PIL
// (resample=2).
std::vector<std::uint8_t> resize_pillow_bilinear(const std::uint8_t* rgb, std::int32_t height,
                                                 std::int32_t width, std::int32_t output_height,
                                                 std::int32_t output_width);

struct TiledImage {
    // [max_image_tiles, 3, tile_size, tile_size]; tiles past the image are zero.
    std::vector<float> pixel_values;
    // 1-based index of the tile grid in the supported grids, as the reference.
    std::int32_t aspect_ratio_id{0};
    // 1 for the image's tiles, 0 for padding tiles.
    std::vector<std::int32_t> aspect_ratio_mask;
    std::int32_t num_tiles{0};
};

// MllamaImageProcessor: resize onto the chosen canvas keeping the aspect
// ratio, pad the canvas with black, rescale in float64 and store float32,
// normalize in float32, then split it into row-major tiles.
TiledImage preprocess_image(const std::uint8_t* rgb, std::int32_t height, std::int32_t width,
                            const ImageProcessing& config);

} // namespace trtmc::mllama
