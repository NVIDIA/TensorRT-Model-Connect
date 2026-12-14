/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "trtmc/internal/image.h"

#include <string>
#include <string_view>
#include <vector>

namespace trtmc::pp_ocrv6_tiny_rec {

inline constexpr int kHeight = 48;
inline constexpr int kMinWidth = 320;
inline constexpr int kMaxWidth = 3200;
inline constexpr int kVocabulary = 6906;

struct PreparedImage {
    int width;
    std::vector<float> pixels;
};

int resized_width(std::uint32_t height, std::uint32_t width);
PreparedImage prepare_image(const internal::ImageView& image);
std::vector<std::string> parse_characters(std::string_view serialized);
TextResult decode_ctc(const float* logits, int timesteps, const std::vector<std::string>& alphabet);

} // namespace trtmc::pp_ocrv6_tiny_rec
