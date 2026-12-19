/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace trtmc::longcat_video_avatar {

inline constexpr std::size_t kMaxVaeCacheElemsPerTensor = 256ULL * 1024ULL * 1024ULL;
inline constexpr std::size_t kMaxVaeTotalCacheElems = 3ULL * 1024ULL * 1024ULL * 1024ULL;

struct RuntimeConfig {
    std::int32_t schema_version{1};
    std::string family;
    std::string task;
    std::string precision;

    std::int32_t height{480};
    std::int32_t width{832};
    std::int32_t num_frames{93};
    std::int32_t num_latent_frames{24};
    std::int32_t h_lat{60};
    std::int32_t w_lat{104};
    float fps{25.0F};

    std::int32_t default_num_steps{8};
    std::int32_t distill_mix_steps{4};
    float distill_mix_alpha{1.0F};
    std::int32_t num_train_timesteps{1000};
    float flow_shift{7.0F};

    std::int32_t max_sequence_length{512};
    std::int32_t umt5_vocab_size{256384};
    std::int32_t umt5_d_model{4096};
    std::int32_t umt5_eos_id{1};
    std::int32_t umt5_pad_id{0};
    std::int32_t umt5_chunks{2};

    std::int32_t whisper_d_model{1280};
    std::int32_t whisper_num_mel_bins{128};
    std::int32_t whisper_max_source_positions{1500};
    std::int32_t whisper_sampling_rate{16000};
    std::int32_t whisper_n_fft{400};
    std::int32_t whisper_hop_length{160};
    std::int32_t whisper_chunk_length_s{30};

    std::int32_t audio_window{5};
    std::int32_t audio_blocks{5};
    std::int32_t audio_channels{1280};
    std::int32_t audio_context_tokens{32};
    std::int32_t audio_output_dim{768};

    std::int32_t vae_z_dim{16};
    std::int32_t vae_base_dim{96};
    std::vector<std::int32_t> vae_dim_mult{1, 2, 4, 4};
    std::int32_t vae_num_res_blocks{2};
    std::vector<bool> vae_temperal_downsample{false, true, true};
    std::int32_t vae_scale_temporal{4};
    std::int32_t vae_scale_spatial{8};
    std::int32_t vae_decoder_caches{32};

    std::int32_t dit_hidden_size{4096};
    std::int32_t dit_adaln_tembed_dim{512};
    std::array<std::int32_t, 3> dit_patch_size{1, 2, 2};
    std::int32_t dit_chunks{6};
};

std::vector<std::vector<std::int64_t>> compute_vae_decoder_cache_shapes(const RuntimeConfig& cfg);
RuntimeConfig parse_runtime_config(std::string_view raw_json);

} // namespace trtmc::longcat_video_avatar
