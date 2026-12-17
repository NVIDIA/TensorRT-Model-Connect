/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <vector>

namespace trtmc::voice_isolator {
std::vector<float> stft(const float* audio, int samples, int n_fft, int hop);
std::vector<float> istft(const std::vector<float>& spectrum, int samples, int n_fft, int hop);
std::vector<float> render(const float* audio, int samples, const std::vector<float>& spectrum,
                          const std::vector<float>& raw, int n_fft, int hop);
} // namespace trtmc::voice_isolator
