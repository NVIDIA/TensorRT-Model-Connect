/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "trtmc/task.h"
namespace trtmc::pe_audio_video {
std::vector<float> preprocess(Span<const VideoFrameView> frames);
}
