/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>
#include <vector>

namespace trtmc {
namespace whisper {

namespace detail {

// Internal seam used by the focused frontend tests. Production callers should
// use extract_mel_spectrogram().
std::vector<float> rfft_power(const std::vector<float>& input);

} // namespace detail

struct MelResult {
    std::vector<float> data; // [n_mels, n_frames] row-major
    int32_t n_mels{0};
    int32_t n_frames{0};
};

void validate_mel_filterbank_geometry(int32_t n_freq_bins, int32_t n_fft);

MelResult extract_mel_spectrogram(const float* samples, int32_t n_samples, const float* mel_filters,
                                  int32_t n_freq_bins, int32_t n_mel_bins, int32_t n_fft,
                                  int32_t hop_length, int32_t chunk_length_s, int32_t sample_rate);

} // namespace whisper
} // namespace trtmc
