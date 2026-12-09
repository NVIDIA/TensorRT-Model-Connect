/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "trtmc/internal/image.h"

#include <string>
#include <vector>

namespace trtmc::pp_ocrv5_mobile_rec {

inline constexpr int kHeight = 48;
inline constexpr int kPadWidth = 320;
inline constexpr int kMaxWidth = 3200;
inline constexpr int kClasses = 838;
inline constexpr int kFeatures = 480;

struct Pixels {
    int width;
    int image_width;
    std::vector<float> values;
};

std::vector<std::string> parse_characters(Span<const char> bytes);
Pixels preprocess(const internal::ImageView& image);
TextResult collapse_ctc(Span<const float> scores, const std::vector<std::string>& characters);

} // namespace trtmc::pp_ocrv5_mobile_rec
