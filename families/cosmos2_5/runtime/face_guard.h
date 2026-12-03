/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "trtmc/runtime/trt_module.h"
#include "trtmc/task.h"

#include <array>
#include <span>
#include <vector>

namespace trtmc::cosmos2_5 {

using FaceBox = std::array<float, 4>;
std::vector<FaceBox> face_priors(int height, int width);
std::vector<FaceBox> face_detections(std::span<const FaceBox> priors,
                                     std::span<const float> locations,
                                     std::span<const float> confidence, int height, int width);
void check_guard_video(ITrtModule& module, ImageResult& video);

} // namespace trtmc::cosmos2_5
