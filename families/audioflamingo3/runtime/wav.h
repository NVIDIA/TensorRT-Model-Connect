/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace trtmc::audioflamingo3 {

struct WavAudio {
    std::vector<float> samples; // interleaved
    uint32_t sample_rate{0};
    uint32_t channels{0};
};

// Reads a RIFF/WAVE file with 16-bit or 32-bit integer PCM (value / 2^(bits - 1)) or 32-bit IEEE
// float samples, plain or WAVE_FORMAT_EXTENSIBLE. Other encodings are refused; nothing is resampled
// or mixed down.
WavAudio parse_wav(const std::vector<char>& bytes);
WavAudio read_wav(const std::string& path);

} // namespace trtmc::audioflamingo3
