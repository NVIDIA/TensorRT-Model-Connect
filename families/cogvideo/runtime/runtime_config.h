/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace trtmc::cogvideo {

enum class Precision { kFp16, kBf16, kFp32 };

struct VaeCacheSpec {
    std::string name;
    std::vector<std::int64_t> shape; // [1, C, 2, H, W]
};

struct RuntimeConfig {
    Precision precision{Precision::kFp16};
    std::int32_t height{480};
    std::int32_t width{720};
    std::int32_t num_frames{49};
    std::int32_t text_length{226};
    std::int32_t text_vocab_size{32128};
    std::int32_t text_embed_dim{4096};
    std::int32_t inner_dim{1920};
    std::int32_t latent_channels{16};
    std::int32_t latent_frames{13};
    std::int32_t latent_height{60};
    std::int32_t latent_width{90};
    std::int32_t vae_scale_factor_spatial{8};
    std::int32_t vae_scale_factor_temporal{4};
    double vae_scaling_factor{1.15258426};
    std::int32_t vae_init_latent_frames{3};
    std::int32_t vae_init_output_frames{9};
    std::int32_t vae_step_chunk_count{5};
    std::int32_t vae_step_output_frames{8};
    std::vector<VaeCacheSpec> vae_cache_specs;
    std::int32_t num_train_timesteps{1000};
    double beta_start{0.00085};
    double beta_end{0.012};
    double snr_shift_scale{3.0};
    std::int64_t default_num_inference_steps{50};
    double default_guidance_scale{6.0};
    double default_fps{8.0};

    std::size_t latent_numel() const;
};

RuntimeConfig parse_runtime_config(std::string_view json_text);

} // namespace trtmc::cogvideo
