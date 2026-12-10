/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "trtmc/runtime/tensor.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace trtmc::cogview4 {

struct TextEncoderRuntimeConfig {
    std::int32_t vocab_size{0};
    std::int32_t hidden_size{0};
    DType embed_dtype{DType::kBFloat16};
    std::int32_t pad_token_id{0};
    std::vector<std::int32_t> prefix_token_ids;
    std::vector<std::int32_t> suffix_token_ids;
};

struct SchedulerRuntimeConfig {
    std::int32_t num_train_timesteps{1000};
    std::int32_t base_image_seq_len{256};
    std::int32_t max_image_seq_len{4096};
    double base_shift{0.25};
    double max_shift{0.75};
    std::int32_t default_num_steps{50};
    double default_cfg_scale{5.0};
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
    std::int32_t max_sequence_length{1024};
    std::int32_t max_padded_seq_len{1024};
    std::int32_t prompt_pad_multiple{16};
    TextEncoderRuntimeConfig text_encoder;
    SchedulerRuntimeConfig scheduler;

    std::int32_t patch_height() const noexcept { return latent_height / patch_size; }
    std::int32_t patch_width() const noexcept { return latent_width / patch_size; }
    std::int32_t image_seq_len() const noexcept { return patch_height() * patch_width(); }
    std::size_t latent_count() const noexcept {
        return static_cast<std::size_t>(latent_channels) * static_cast<std::size_t>(latent_height) *
               static_cast<std::size_t>(latent_width);
    }
};

RuntimeConfig parse_runtime_config(const std::string& json_text);

} // namespace trtmc::cogview4
