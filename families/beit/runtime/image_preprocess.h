/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>
#include <vector>

namespace trtmc::beit {

inline constexpr std::uint32_t kImageSize = 224;
inline constexpr std::uint64_t kMaxPixels = 32ULL * 1024 * 1024;

std::vector<float> preprocess_image(const float* pixels, std::uint32_t height, std::uint32_t width,
                                    std::uint32_t output_height, std::uint32_t output_width);

} // namespace trtmc::beit
