/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "trtmc/internal/image.h"

#include <cstdint>
#include <vector>

namespace trtmc::deepseek_vl_hybrid {

inline constexpr std::int32_t kHighSize = 1024;
inline constexpr std::int32_t kLowSize = 384;
inline constexpr std::int32_t kImageTokens = 576;

struct ModelPixels {
    std::vector<float> low;
    std::vector<float> high;
};

ModelPixels preprocess(const internal::ImageView& image);

} // namespace trtmc::deepseek_vl_hybrid
