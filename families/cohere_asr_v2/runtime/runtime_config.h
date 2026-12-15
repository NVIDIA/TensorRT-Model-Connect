/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "trtmc/runtime/tensor.h"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace trtmc::cohere_asr_v2 {

struct FrontendConfig {
    std::int32_t feature_size{128};
    std::int32_t sampling_rate{16000};
    std::int32_t hop_length{160};
    std::int32_t n_fft{512};
    std::int32_t win_length{400};
    double preemphasis{0.97};
    double dither{1e-5};
    double max_audio_clip_s{35.0};
    double overlap_chunk_second{5.0};
    std::int32_t max_chunk_samples{560000};
    std::int32_t overlap_samples{80000};
    std::int32_t min_energy_window_samples{1600};
    std::int32_t max_mel_frames{3501};
};

struct PromptIds {
    std::int32_t decoder_start_id{0};
    std::int32_t start_of_context_id{0};
    std::int32_t start_of_transcript_id{0};
    std::int32_t pnc_id{0};
    std::int32_t verbatim_id{0};
    std::int32_t clean_id{0};
    std::int32_t unklang_id{0};
    std::int32_t eos_id{0};
    std::int32_t pad_id{0};
    std::unordered_map<std::string, std::int32_t> language_ids;
};

struct RuntimeConfig {
    DType cache_dtype{DType::kBFloat16};
    std::int32_t prompt_length{6};
    std::int32_t max_target_positions{512};
    std::int32_t max_enc_frames{438};
    std::int32_t num_mel_bins{128};
    std::int32_t subsampling_factor{8};
    std::int32_t vocab_size{16384};
    std::int32_t num_layers{8};
    std::int32_t num_attention_heads{8};
    std::int32_t num_key_value_heads{4};
    std::int32_t head_dim{128};
    FrontendConfig frontend;
    PromptIds prompt_ids;
    std::unordered_set<std::int32_t> special_ids;
    std::vector<std::string> pieces;
};

std::int64_t subsampled_length(std::int64_t input_frames, std::int32_t subsampling_factor);
RuntimeConfig parse_runtime_config(const std::vector<char>& bytes);
std::vector<float> parse_mel_filters(const std::vector<char>& bytes, std::int32_t num_mels,
                                     std::int32_t num_freq_bins);

} // namespace trtmc::cohere_asr_v2
