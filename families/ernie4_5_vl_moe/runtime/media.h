/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "trtmc/internal/image.h"

namespace trtmc::ernie4_5_vl_moe {

struct ImageSize {
    int height;
    int width;
};

struct FramePatches {
    int rows;
    int columns;
    std::vector<uint16_t> values;
    std::vector<float> phases;
};

ImageSize resize_shape(ImageSize original, bool video, int max_patches);
FramePatches frame_patches(const internal::ImageView& view, ImageSize output);

} // namespace trtmc::ernie4_5_vl_moe
