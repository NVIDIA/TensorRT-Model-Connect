/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>
#include <vector>

namespace trtmc::fun_asr_nano {

// The Kaldi filter-bank frontend FunASR Nano's reference feature extractor calls, with
// every constant resolved at bundle time. The analysis window and the mel
// filters are built by the family's Python side and carried in the bundle, so
// the mel scale is spelled out once rather than twice.
struct FbankConfig {
    std::int32_t sample_rate{16000};
    std::int32_t frame_length{400};
    std::int32_t frame_shift{160};
    std::int32_t n_fft{512};
    std::int32_t num_mel_bins{80};
    std::int32_t max_length{398};
    float mel_floor{1.1920928955078125e-07F};
    float preemphasis{0.97F};
    std::vector<float> window;      // [frame_length]
    std::vector<float> mel_filters; // [num_mel_bins, n_fft / 2 + 1], row-major
};

// Frames the waveform the way Kaldi's snip_edges does: whole frames only, with
// no centring and no padding at either end.
std::int64_t compute_fun_asr_nano_frame_count(std::int64_t num_samples, std::int32_t frame_length,
                                              std::int32_t frame_shift);

// One frame, in Kaldi's order: remove the DC offset, pre-emphasise against the
// frame's own replicated first sample, then window. Writes frame_length values.
void compute_fun_asr_nano_frame(const float* samples, const FbankConfig& config, float* frame);

// Power spectrum of a real signal zero-padded to config.n_fft, which Kaldi has
// already rounded up to a power of two. Returns n_fft / 2 + 1 values.
std::vector<float> compute_fun_asr_nano_power_spectrum(const float* frame,
                                                       const FbankConfig& config);

// Raw log-mel features in frame-major order, without cepstral normalization.
std::vector<float> compute_fun_asr_nano_features(const float* samples, std::int64_t num_samples,
                                                 const FbankConfig& config);

// Kaldi frame features stacked in seven-frame windows at stride six, repeating
// edge frames. Returns only valid LFR rows; the runtime pads for its engine.
std::vector<float> compute_lfr_features(const float* samples, std::int64_t count,
                                        const FbankConfig& config);

} // namespace trtmc::fun_asr_nano
