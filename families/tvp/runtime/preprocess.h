/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "trtmc/internal/image.h"

#include <array>

namespace trtmc::tvp {

inline constexpr int kFrameSize = 448;
inline constexpr int kNumFrames = 48;
inline constexpr int kTextLength = 100;

struct FrameNormalization {
    std::array<float, 3> mean, std;
};

void preprocess(const internal::ImageView&, const FrameNormalization&, float* output);

} // namespace trtmc::tvp
