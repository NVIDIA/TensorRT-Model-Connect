/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>
#include <vector>

namespace trtmc {

// Pillow's filter numbers, as a preprocessor config spells them.
enum class VivitResample : std::int32_t { kBilinear = 2, kBicubic = 3 };

// Interleaved RGB float input in [0,1], Pillow bilinear shortest-edge resize,
// center crop, then the checkpoint's offset rescaling to [-1,1].
std::vector<float> preprocess_vivit_image(const float* image_pixels, std::int32_t image_height,
                                          std::int32_t image_width);

} // namespace trtmc
