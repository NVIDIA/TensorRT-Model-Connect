/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "trtmc/task.h"

#include <vector>
namespace trtmc::llava_next_video {
std::vector<float> preprocess(Span<const VideoFrameView>, const std::vector<float>&,
                              const std::vector<float>&);
}
