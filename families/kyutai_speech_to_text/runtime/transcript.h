/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "trtmc/runtime/span.h"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace trtmc::kyutai_speech_to_text {

inline constexpr int kSampleRate = 24000;
inline constexpr int kFrameSamples = 1920;
inline constexpr int kPrefixSamples = kSampleRate;
inline constexpr int kSuffixSamples = 84000;
inline constexpr int kCodebooks = 32;
inline constexpr int kVocabulary = 4001;
inline constexpr int kAudioBos = 2048;
inline constexpr int kTextBos = 48000;

std::int32_t frame_count(std::size_t samples, int capacity);
std::vector<float> prepare_audio(Span<const float> samples, int capacity);
std::array<std::int32_t, kCodebooks + 1> embedding_indices(std::int32_t token,
                                                           Span<const std::int32_t> codes);
void validate_pieces(const std::vector<std::string>& pieces);
std::string decode(Span<const std::int32_t> tokens, const std::vector<std::string>& pieces);

} // namespace trtmc::kyutai_speech_to_text
