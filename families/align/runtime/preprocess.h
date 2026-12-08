/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace trtmc::align {

inline constexpr std::size_t kTextLength = 64;
inline constexpr std::int32_t kImageSize = 289;

struct TextInputs {
    std::array<std::int32_t, kTextLength> ids{};
    std::array<float, kTextLength> attention_bias{};
};

class WordPiece {
  public:
    explicit WordPiece(std::string_view vocabulary);
    TextInputs encode(std::string_view text) const;
    std::size_t size() const noexcept { return vocab_.size(); }

  private:
    std::unordered_map<std::string, std::int32_t> vocab_;
};

std::vector<float> prepare_pixels(std::span<const float> rgb, std::int32_t height,
                                  std::int32_t width);

float relevance(std::span<const float> image, std::span<const float> text, float temperature);

} // namespace trtmc::align
