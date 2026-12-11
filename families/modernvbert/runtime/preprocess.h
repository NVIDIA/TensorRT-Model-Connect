/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "trtmc/runtime/span.h"

#include <cstdint>
#include <string>
#include <vector>

namespace trtmc::modernvbert {
inline constexpr std::size_t kMaxDecodedPixels = 32U * 1024U * 1024U;
struct TiledImage {
    int32_t rows{0}, columns{0};
    std::vector<std::vector<float>> views;
};
TiledImage tile_image(Span<const float> rgb, int32_t height, int32_t width);
std::string image_prompt(int32_t rows, int32_t columns, int32_t sequence_length);
} // namespace trtmc::modernvbert
