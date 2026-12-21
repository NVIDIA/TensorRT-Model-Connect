/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "trtmc/task.h"

#include <vector>

namespace trtmc::timesformer {

inline constexpr int kFrames = 8;
inline constexpr int kImageSize = 224;
inline constexpr int kClasses = 400;
std::vector<float> preprocess(const VideoFrameView& frame);

} // namespace trtmc::timesformer
