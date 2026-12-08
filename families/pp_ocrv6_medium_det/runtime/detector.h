/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "trtmc/internal/perception.h"

#include <vector>

namespace trtmc::pp_ocrv6_medium_det {

struct PreparedImage {
    int height;
    int width;
    std::vector<float> pixels;
};

PreparedImage prepare_image(const float* rgb, int height, int width);

internal::DetectedBoxesResult decode_map(const float* probability, int map_height, int map_width,
                                         int image_height, int image_width);

} // namespace trtmc::pp_ocrv6_medium_det
