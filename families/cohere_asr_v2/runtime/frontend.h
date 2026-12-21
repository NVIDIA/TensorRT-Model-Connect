/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/cohere_asr_v2/runtime/runtime_config.h"

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace trtmc::cohere_asr_v2 {

struct MelFeatures {
    // Row-major [num_frames, feature_size], with frames >= valid_frames zeroed.
    std::vector<float> data;
    std::int32_t num_frames{0};
    std::int32_t valid_frames{0};
};

// Energy-based long-audio chunk splitter matching CohereAsrFeatureExtractor.
// Returns half-open [start, end) sample intervals covering the waveform.
std::vector<std::pair<std::size_t, std::size_t>>
split_audio_chunks_energy(const float* samples, std::size_t num_samples, const FrontendConfig& cfg);

// Compute normalized log-mel spectrogram matching CohereAsrFeatureExtractor.
MelFeatures extract_mel_features(const float* samples, std::size_t num_samples,
                                 const FrontendConfig& cfg, const std::vector<float>& mel_filters);

} // namespace trtmc::cohere_asr_v2
