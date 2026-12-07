/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "trtmc/runtime/tensor.h"

#include <array>
#include <cstdint>
#include <string>

namespace trtmc::glm_image {

struct ArRuntimeConfig {
    std::int32_t vocab_size{0};
    std::int32_t vision_vocab_size{0};
    std::int32_t codebook_size{0};
    std::int32_t hidden_size{0};
    std::int32_t num_layers{0};
    std::int32_t num_key_value_heads{0};
    std::int32_t head_dim{0};
    std::int32_t rotary_dim{0};
    float rope_theta{10000.0F};
    std::array<std::int32_t, 3> mrope_section{8, 12, 12};
    DType embed_dtype{DType::kBFloat16};
    std::string bos_token;
    std::string eos_token;
    std::string grid_bos_token;
    std::string grid_eos_token;
    std::int32_t bos_token_id{0};
    std::int32_t eos_token_id{0};
    std::int32_t grid_bos_token_id{0};
    std::int32_t grid_eos_token_id{0};
    bool default_do_sample{true};
    double default_temperature{0.9};
    double default_top_p{0.75};
    std::int32_t default_top_k{16512};
};

struct ByT5RuntimeConfig {
    std::int32_t vocab_size{0};
    std::int32_t d_model{0};
    std::int32_t pad_token_id{0};
    std::int32_t eos_token_id{1};
    std::int32_t relative_attention_num_buckets{32};
    std::int32_t relative_attention_max_distance{128};
};

struct SchedulerRuntimeConfig {
    std::int32_t num_train_timesteps{1000};
    std::int32_t base_image_seq_len{256};
    std::int32_t max_image_seq_len{4096};
    double base_shift{0.25};
    double max_shift{0.75};
    std::int32_t default_num_steps{50};
    double default_cfg_scale{1.5};
};

struct RuntimeConfig {
    DType compute_dtype{DType::kBFloat16};
    std::int32_t image_height{0};
    std::int32_t image_width{0};
    std::int32_t image_channels{3};
    std::int32_t latent_channels{16};
    std::int32_t latent_height{0};
    std::int32_t latent_width{0};
    std::int32_t patch_size{2};
    std::int32_t vae_scale_factor{8};
    std::int32_t token_h{0};
    std::int32_t token_w{0};
    std::int32_t prev_token_h{0};
    std::int32_t prev_token_w{0};
    std::int32_t max_ar_seq_len{0};
    std::int32_t max_glyph_seq_len{0};
    ArRuntimeConfig ar;
    ByT5RuntimeConfig byt5;
    SchedulerRuntimeConfig scheduler;

    std::int32_t patch_height() const noexcept { return latent_height / patch_size; }
    std::int32_t patch_width() const noexcept { return latent_width / patch_size; }
    std::int32_t image_seq_len() const noexcept { return patch_height() * patch_width(); }
    std::int32_t preview_tokens() const noexcept { return prev_token_h * prev_token_w; }
    std::int32_t target_tokens() const noexcept { return token_h * token_w; }
    std::int32_t ar_max_new_tokens() const noexcept {
        return preview_tokens() + target_tokens() + 1;
    }
    std::size_t latent_count() const noexcept {
        return static_cast<std::size_t>(latent_channels) * static_cast<std::size_t>(latent_height) *
               static_cast<std::size_t>(latent_width);
    }
};

RuntimeConfig parse_runtime_config(const std::string& json_text);

} // namespace trtmc::glm_image
