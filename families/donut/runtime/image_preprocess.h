/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>
#include <vector>

namespace trtmc::donut {

inline constexpr std::uint32_t kImageHeight = 2560;
inline constexpr std::uint32_t kImageWidth = 1920;
inline constexpr std::uint64_t kMaxPixels = 32ULL * 1024 * 1024;

std::vector<float> preprocess_image(const float* pixels, std::uint32_t height, std::uint32_t width,
                                    std::uint32_t output_height, std::uint32_t output_width);

} // namespace trtmc::donut
