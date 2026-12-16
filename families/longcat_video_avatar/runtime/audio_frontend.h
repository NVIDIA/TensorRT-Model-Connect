/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/longcat_video_avatar/runtime/runtime_config.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace trtmc::longcat_video_avatar {

// Prepare 16 kHz mono speech PCM padded/trimmed to (num_frames / fps + 1.0) seconds.
std::vector<float> prepare_speech_pcm(const float* samples, std::size_t num_samples,
                                      std::int32_t sample_rate, std::int32_t channels,
                                      const RuntimeConfig& cfg);

// Extract HuggingFace WhisperFeatureExtractor log-mel spectrogram [n_mels, n_frames_out]
// where n_frames_out = chunk_length_s * sample_rate / hop_length (3000 for 30s).
std::vector<float> extract_whisper_log_mel(const float* samples, std::int32_t n_samples,
                                           const float* mel_filters, std::int32_t n_freq_bins,
                                           std::int32_t n_mel_bins, std::int32_t n_fft,
                                           std::int32_t hop_length, std::int32_t chunk_length_s,
                                           std::int32_t sample_rate);

// Linear interpolation with align_corners=True from [in_len, blocks, d_model] to
// [out_len, blocks, d_model].
std::vector<float> interpolate_audio_features(const float* features, std::int32_t in_len,
                                              std::int32_t out_len, std::int32_t blocks,
                                              std::int32_t d_model);

struct WindowedAudioInputs {
    // [1, 1, audio_window, audio_blocks, audio_channels] in BF16 bits
    std::vector<std::uint16_t> first_frame_bf16;
    // [1, num_latent_frames - 1, audio_window - 1 + vae_scale, audio_blocks, audio_channels] in
    // BF16 bits
    std::vector<std::uint16_t> latter_frames_bf16;
};

// Build windowed first-frame and latter-frame audio embeddings matching LongCatVideoAvatarDiT.
WindowedAudioInputs build_windowed_audio_inputs(const float* full_audio_emb,
                                                std::int32_t total_video_frames,
                                                const RuntimeConfig& cfg);

std::uint16_t f32_to_bf16(float value);
std::uint16_t f32_to_f16(float value);
float bf16_to_f32(std::uint16_t bits);

} // namespace trtmc::longcat_video_avatar
