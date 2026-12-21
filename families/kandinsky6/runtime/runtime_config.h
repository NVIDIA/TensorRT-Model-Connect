/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace trtmc::kandinsky6 {

struct RuntimeConfig {
    std::string task;
    std::int32_t height{480};
    std::int32_t width{864};
    std::int32_t num_frames{121};
    std::int32_t num_latent_frames{31};
    std::int32_t latent_height{60};
    std::int32_t latent_width{108};
    std::int32_t audio_latent_length{218};
    std::int32_t audio_samples{223232};
    double default_fps{24.0};
    std::int32_t default_steps{10};
    double default_guidance_scale{1.0};
    std::int32_t max_sequence_length{128};
    std::int32_t qwen_template_prefix_tokens{129};
    std::string prompt_template;
    std::string default_negative_prompt;

    std::int32_t qwen_chunks{4};
    std::int32_t dit_chunks{4};
    std::vector<std::int32_t> vae_decoder_tile_lengths;
    std::int32_t vocoder_stages{6};
    std::vector<std::int32_t> vocoder_upsample_rates;

    std::int32_t qwen_vocab_size{152064};
    std::int32_t qwen_hidden_size{3584};
    std::int32_t qwen_pad_token_id{151643};

    std::int32_t clip_vocab_size{49408};
    std::int32_t clip_hidden_size{768};
    std::int32_t clip_max_length{77};

    std::int32_t in_visual_dim{16};
    std::int32_t out_visual_dim{160};
    std::int32_t in_audio_dim{40};
    std::int32_t out_audio_dim{400};
    std::int32_t model_dim{1792};
    std::int32_t model_dim_a{896};
    std::int32_t time_dim{512};
    std::int32_t time_dim_a{512};
    std::array<std::int32_t, 3> patch_size{1, 2, 2};
    std::array<std::int32_t, 3> axes_dims{16, 24, 24};
    std::array<double, 3> scale_factor{1.0, 2.0, 2.0};
    bool visual_cond{true};
    std::int32_t visual_token_type_num_embeddings{2};

    double vae_scaling_factor{0.476986};
    std::int32_t vae_spatial_compression{8};
    std::int32_t vae_temporal_compression{4};

    std::int32_t audio_sample_rate{44100};
    std::int32_t audio_mel_bins{128};
    std::int32_t audio_hop_length{512};
    double audio_scaling_factor{0.417};
    std::int32_t vocoder_initial_channel{1536};

    std::int32_t num_train_timesteps{1000};
    double piflow_shift{5.0};
    std::int32_t piflow_n_grid{10};
    double piflow_eps{1e-6};
    double piflow_final_step_size_scale{0.5};
    std::int32_t piflow_num_policy_substeps{128};

    std::int32_t head_dim() const noexcept { return axes_dims[0] + axes_dims[1] + axes_dims[2]; }
    std::int32_t visual_input_channels() const noexcept {
        return visual_cond ? (2 * in_visual_dim + 1) : in_visual_dim;
    }
};

RuntimeConfig parse_runtime_config(std::string_view json_text);

} // namespace trtmc::kandinsky6
