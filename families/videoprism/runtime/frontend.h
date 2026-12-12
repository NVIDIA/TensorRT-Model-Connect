/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "trtmc/internal/image.h"

#include <array>
#include <memory>
#include <string_view>

namespace trtmc::videoprism {

inline constexpr int kFrames = 16;
inline constexpr int kSide = 288;
inline constexpr int kWidth = 768;
inline constexpr std::size_t kTokens = 64;
inline constexpr std::size_t kFrameElements = 3U * kSide * kSide;
inline constexpr std::size_t kMaxCandidates = 256;
inline constexpr std::size_t kMaxTokenizerBytes = 4U << 20;

void prepare_frame(const internal::ImageView& frame, float* destination);

struct TextInput {
    std::array<std::int32_t, kTokens> ids{};
    std::array<float, kTokens + 1> padding{};
};

class Tokenizer {
  public:
    explicit Tokenizer(std::string_view json);
    ~Tokenizer();
    TextInput encode(std::string_view text) const;

  private:
    struct Data;
    std::unique_ptr<Data> data_;
};

} // namespace trtmc::videoprism
