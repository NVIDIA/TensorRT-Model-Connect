/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "trtmc/task.h"

#include <cstdint>
#include <vector>

namespace trtmc::swin2sr {

inline constexpr int kScale = 2;
inline constexpr int kMinImageSize = 8;
inline constexpr int kMaxImageSize = 511;

struct Geometry {
    std::int32_t height;
    std::int32_t width;

    void validate() const;
    std::int32_t padded_height() const;
    std::int32_t padded_width() const;
};

std::vector<float> prepare_image(const float* rgb, Geometry geometry);
ImageResult unpack_image(const float* planar, Geometry geometry);

} // namespace trtmc::swin2sr
