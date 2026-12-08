/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "trtmc/runtime/span.h"

#include <cstddef>
#include <vector>

namespace trtmc::speech_to_text {

inline constexpr int kSampleRate = 16000;
inline constexpr int kMaxSamples = 30 * kSampleRate;
inline constexpr int kMelBins = 80;
inline constexpr int kWindow = 400;
inline constexpr int kHop = 160;
inline constexpr int kMaxFrames = 1 + (kMaxSamples - kWindow) / kHop;
inline constexpr int kEncoderFrames = (kMaxFrames + 3) / 4;

struct Features {
    int frames;
    // TensorRT convolution layout is [1, kMelBins, kMaxFrames, 1].
    std::vector<float> values;
};

Features extract_features(Span<const float> audio);

} // namespace trtmc::speech_to_text
