/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "trtmc/internal/image.h"

#include <array>
#include <cstdint>
#include <vector>

namespace trtmc::got_ocr2 {

inline constexpr std::int32_t kImageSize = 1024;
inline constexpr std::int32_t kImageTokens = 256;

struct ImageConfig {
    double rescale_factor{1.0 / 255.0};
    std::array<float, 3> mean{};
    std::array<float, 3> standard_deviation{};
};

std::vector<float> preprocess(const internal::ImageView&, const ImageConfig&);

} // namespace trtmc::got_ocr2
