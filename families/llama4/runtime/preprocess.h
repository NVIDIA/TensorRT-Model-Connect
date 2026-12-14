/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace trtmc::llama4 {

struct PreprocessConfig {
    int tile_size{336};
    int max_patches{16};
    bool resize_to_max_canvas{false};
    float rescale_factor{1.0F / 255.0F};
    std::array<float, 3> image_mean{0.5F, 0.5F, 0.5F};
    std::array<float, 3> image_std{0.5F, 0.5F, 0.5F};
};

struct ImageTilingPlan {
    int ratio_h{1};
    int ratio_w{1};
    int num_tiles{1};
};

struct ProcessedImage {
    int ratio_h{1};
    int ratio_w{1};
    int num_tiles{1};
    // Contiguous [num_tiles, 3, tile_size, tile_size] stored as IEEE BF16 bit patterns.
    std::vector<std::uint16_t> tiles_bf16;
};

std::uint16_t float_to_bf16(float value);
float bf16_to_float(std::uint16_t bits);

void validate_preprocess_config(const PreprocessConfig& cfg);
ImageTilingPlan plan_image_tiling(std::size_t height, std::size_t width,
                                  const PreprocessConfig& cfg);

ProcessedImage preprocess_image(const float* rgb_f32, std::size_t count, std::size_t height,
                                std::size_t width, const PreprocessConfig& cfg);

} // namespace trtmc::llama4
