/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "pipeline.h"

namespace trtmc::cosmos2_5 {

std::vector<float> canny_video(internal::VideoView source, const Geometry& geometry);

ImageResult resize_output_video(const ImageResult& video, std::int32_t height, std::int32_t width);

} // namespace trtmc::cosmos2_5
