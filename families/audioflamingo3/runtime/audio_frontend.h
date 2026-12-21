/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace trtmc::audioflamingo3 {

// The checkpoint's WhisperFeatureExtractor settings and the processor's windowing (runtime.json
// "audio").
struct AudioFrontendConfig {
    int32_t sampling_rate{16000};
    int32_t n_fft{400};
    int32_t hop_length{160};
    int32_t num_mel_bins{128};
    int32_t window_samples{480000}; // one 30 s window
    int32_t window_frames{3000};    // mel frames of one window
    int32_t max_windows{20};        // the processor keeps the first 600 s
    std::vector<float> mel_filters; // [n_fft / 2 + 1, num_mel_bins], row-major

    void validate() const;
};

// One processor window: [offset, offset + length) of the input samples.
struct WindowSpan {
    std::size_t offset{0};
    int32_t length{0};
};

// The processor's windows: max(1, ceil(n / window)) windows, at most max_windows (later samples are
// dropped).
std::vector<WindowSpan> split_windows(std::size_t sample_count, const AudioFrontendConfig& config);

// Valid mel frames of a window of `length` samples (the feature extractor's attention mask):
// ceil(length / hop).
int32_t valid_frames(int32_t length, const AudioFrontendConfig& config);

// Projected audio rows a window contributes after the stride-2 convolution and the 2x average pool:
// ((frames - 1) / 2 + 1) / 2. Summed over windows this equals the processor's placeholder count.
int32_t audio_rows(int32_t frames);

// Log-mel features [num_mel_bins, window_frames] (row-major) of one window, zero-padded to
// window_samples, as the torch path of WhisperFeatureExtractor computes them: centred STFT with
// reflect padding and a periodic Hann window, power spectrum, Slaney mel bank, log10 with a 1e-10
// floor, the window maximum minus 8 as a floor, then (x + 4) / 4; the STFT's last frame is dropped.
std::vector<float> log_mel(const float* samples, int32_t length, const AudioFrontendConfig& config);

namespace detail {

// Power spectrum |rfft(x)|^2 of one frame (bins n / 2 + 1); seam for the focused front-end tests.
std::vector<double> rfft_power(const std::vector<double>& frame);

} // namespace detail

} // namespace trtmc::audioflamingo3
