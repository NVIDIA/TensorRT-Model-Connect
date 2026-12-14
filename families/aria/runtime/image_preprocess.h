/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <array>
#include <cstdint>
#include <vector>

namespace trtmc::aria {

struct ImageProcessorConfig {
    int32_t max_image_size{980};
    int32_t min_image_size{336};
    int32_t patch_size{14};
    int32_t patches_per_side{70}; // vision_config.image_size / patch_size
    int32_t patch_grid_side{70};  // max_image_size / patch_size
    int32_t tokens_per_image{256};
    std::array<float, 3> mean{0.5F, 0.5F, 0.5F};
    std::array<float, 3> stddev{0.5F, 0.5F, 0.5F};
    bool bf16_coords{true};
};

struct PreprocessedImage {
    int32_t resized_height{0};
    int32_t resized_width{0};
    std::vector<float> pixel_values;         // [3, max_image_size, max_image_size] CHW
    std::vector<int32_t> position_ids;       // [num_patches]
    std::vector<float> patch_attention_mask; // [num_patches] (0.0 valid, -inf padded)
};

// Round float32 to IEEE-754 bfloat16 (round-to-nearest-even) and widen back to float32.
float round_to_bf16(float value);

// Preprocess one HWC uint8 RGB image matching AriaImageProcessor + Idefics3VisionEmbeddings.
PreprocessedImage preprocess_image(const uint8_t* rgb_hwc, int32_t height, int32_t width,
                                   const ImageProcessorConfig& cfg);

} // namespace trtmc::aria
