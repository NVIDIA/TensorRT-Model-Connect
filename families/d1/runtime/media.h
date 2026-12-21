/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace trtmc::d1 {

// The released processor's settings (bundle runtime.json "image"), checked at build and load.
struct ImageSettings {
    std::int32_t patch_size{16};
    std::int32_t downsample{2};
    std::int32_t tile_size{512};
    std::int32_t min_image_tokens{64};
    std::int32_t max_image_tokens{256};
    std::int32_t max_patches{1024};
    double max_pixels_tolerance{2.0};
    std::int64_t cap_pixels{1024 * 1024};
    // Tile grids (columns, rows) in the order the reference ranks them.
    std::vector<std::pair<std::int32_t, std::int32_t>> grids;
};

// One crop the vision tower reads: a tile or the thumbnail, cut into normalized 16x16 patches,
// (row, column, channel) within a patch.
struct Crop {
    std::int32_t grid_height{0}; // patches
    std::int32_t grid_width{0};
    std::vector<float> patches; // [grid_height * grid_width, patch * patch * 3]
};

struct PreparedImage {
    std::vector<Crop> crops; // tiles row by row, then the thumbnail
    std::string markup;      // the token text that replaces the image's "<image>"
};

// The released pipeline for one RGB image (height x width x 3 bytes): capped at `cap_pixels` with
// Pillow's bicubic filter, then the LFM2-VL processor (smart resize, tiles and thumbnail,
// torchvision's uint8 bicubic antialias resize, rescale and normalize, patch cut).
PreparedImage prepare_image(const std::vector<std::uint8_t>& rgb, std::int32_t height,
                            std::int32_t width, const ImageSettings& settings);

// The number of prompt tokens prepare_image's markup takes for an image of this size, computed
// from the size alone; refuses an image whose crop exceeds the vision tower's patch budget.
std::int64_t image_token_count(std::int32_t height, std::int32_t width,
                               const ImageSettings& settings);

// The position table (side x side x dim, BF16 bits) resampled to a grid the way the reference
// does on CUDA: separable antialiased bilinear, BF16 weights and a BF16 row buffer.
std::vector<std::uint16_t> resample_positions(const std::vector<std::uint16_t>& table,
                                              std::int32_t side, std::int32_t dim,
                                              std::int32_t grid_height, std::int32_t grid_width);

// Patch rows in the order the 2x2 pixel unshuffle concatenates them: for each output token,
// (2i, 2j), (2i, 2j + 1), (2i + 1, 2j), (2i + 1, 2j + 1).
std::vector<std::int32_t> unshuffle_order(std::int32_t grid_height, std::int32_t grid_width);

// Exposed for tests: the two uint8 resamplers.
std::vector<std::uint8_t> pillow_bicubic(const std::vector<std::uint8_t>& rgb, std::int32_t height,
                                         std::int32_t width, std::int32_t out_height,
                                         std::int32_t out_width);
std::vector<std::uint8_t> torch_bicubic_aa(const std::vector<std::uint8_t>& rgb,
                                           std::int32_t height, std::int32_t width,
                                           std::int32_t out_height, std::int32_t out_width);

std::uint16_t to_bf16(float value);
float from_bf16(std::uint16_t bits);

} // namespace trtmc::d1
