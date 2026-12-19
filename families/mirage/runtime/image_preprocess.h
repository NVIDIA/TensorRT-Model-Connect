/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "trtmc/internal/language.h"

#include <cstdint>
#include <vector>

namespace trtmc::mirage {

struct LetterboxResult {
    // NCHW [1, 3, canvas, canvas] float32 in [-1, 1] inside valid [0..lb_h, 0..lb_w), zero padded.
    std::vector<float> canvas_nchw;
    std::int32_t orig_width{0};
    std::int32_t orig_height{0};
    std::int32_t lb_width{0};
    std::int32_t lb_height{0};
    std::int32_t grid_h{0};
    std::int32_t grid_w{0};
    double scale_x{1.0};
    double scale_y{1.0};
};

std::vector<std::uint8_t> to_rgb8(const internal::ImageView& image);

LetterboxResult letterbox_nchw(const internal::ImageView& image, std::int32_t canvas = 512);

} // namespace trtmc::mirage
