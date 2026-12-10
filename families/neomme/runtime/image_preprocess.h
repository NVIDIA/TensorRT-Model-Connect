/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

namespace trtmc::neomme {

struct PreprocessConfig {
    bool do_resize{true};
    bool do_rescale{true};
    bool do_normalize{true};
    std::int32_t patch_size{32};
    std::int32_t resample{2};
    double rescale_factor{1.0 / 255.0};
    std::array<float, 3> image_mean{0.5F, 0.5F, 0.5F};
    std::array<float, 3> image_std{0.5F, 0.5F, 0.5F};
    std::optional<std::int32_t> max_side;
    std::optional<std::int32_t> min_pixels;
    std::optional<std::int32_t> max_pixels;
};

struct PatchFootprint {
    float x_min{0.0F};
    float y_min{0.0F};
    float x_max{0.0F};
    float y_max{0.0F};
};

struct PreprocessedImage {
    std::vector<float> patches; // [grid_height * grid_width, 3 * patch_size * patch_size]
    std::int32_t grid_height{0};
    std::int32_t grid_width{0};
    std::int32_t resized_height{0};
    std::int32_t resized_width{0};
};

void validate_preprocess_config(const PreprocessConfig& config);

std::pair<std::int32_t, std::int32_t>
get_resize_output_size(std::int32_t height, std::int32_t width, const PreprocessConfig& config);

PatchFootprint compute_patch_footprint(std::int32_t row, std::int32_t col, std::int32_t patch_size,
                                       std::int32_t resized_height, std::int32_t resized_width);

PreprocessedImage preprocess_neomme_image(const float* rgb_f32, std::int32_t height,
                                          std::int32_t width, const PreprocessConfig& config,
                                          std::int32_t max_patches,
                                          std::int32_t max_sequence_length);

} // namespace trtmc::neomme
