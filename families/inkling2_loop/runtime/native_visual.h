/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "trtmc/runtime/trt_backend.h"

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

namespace trtmc::inkling2_loop {

struct VisualConfig {
    std::int32_t max_tokens{1024};
    std::int32_t num_heads{16};
    std::int32_t patch_size{20};
    std::int32_t spatial_merge_size{2};
    std::int32_t tile_height{40};
    std::int32_t tile_width{40};
    float pad_value{-1.0F};
    float rescale_factor{1.0F / 255.0F};
    std::array<float, 3> image_mean{0.5F, 0.5F, 0.5F};
    std::array<float, 3> image_std{0.5F, 0.5F, 0.5F};
    std::int32_t posemb_grid_size{32};
    std::int32_t head_dim{64};
    float rope_theta{10000.0F};
    std::int32_t text_hidden_size{2304};
};

struct PreparedImage {
    std::int32_t grid_rows{0};
    std::int32_t grid_cols{0};
    std::int32_t num_tokens{0};
    std::int32_t num_patches{0};
    std::vector<std::uint16_t> patches_bf16;
    std::vector<std::int32_t> interp_indices;
    std::vector<float> interp_weights;
    std::vector<float> cos;
    std::vector<float> sin;
};

struct EncodedImage {
    std::int32_t grid_rows{0};
    std::int32_t grid_cols{0};
    std::int32_t num_tokens{0};
    std::vector<std::uint16_t> features_bf16;
};

// Validate visual configuration constants and FP32 pixel normalization endpoints.
void validate_visual_config(const VisualConfig& cfg);

// Compute the visual token count for an RGB image without running vision inference.
std::int32_t compute_image_token_count(std::int32_t width, std::int32_t height,
                                       const VisualConfig& cfg);

// Pure host preprocessing matching Inkling2ImageProcessor + Inkling2VisionModel.
PreparedImage prepare_image_inputs(const std::uint8_t* rgb, std::int32_t width, std::int32_t height,
                                   const VisualConfig& cfg);
PreparedImage prepare_image_inputs_f32(const float* rgb, std::int32_t width, std::int32_t height,
                                       const VisualConfig& cfg);

class NativeVisualEncoder {
  public:
    NativeVisualEncoder(std::unique_ptr<ITrtModule> module, std::unique_ptr<ITrtModule> min_module,
                        VisualConfig cfg);

    const VisualConfig& config() const noexcept { return cfg_; }
    EncodedImage encode_rgb(const std::uint8_t* rgb, std::int32_t width, std::int32_t height);
    EncodedImage encode_rgb_f32(const float* rgb, std::int32_t width, std::int32_t height);

  private:
    EncodedImage encode_prepared(PreparedImage&& prep);

    std::unique_ptr<ITrtModule> module_;
    std::unique_ptr<ITrtModule> min_module_;
    VisualConfig cfg_;
};

} // namespace trtmc::inkling2_loop
