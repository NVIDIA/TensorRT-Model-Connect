/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "trtmc/internal/image.h"

#include <array>
#include <memory>
#include <string_view>

namespace trtmc::x_clip {

inline constexpr int kFrames = 32;
inline constexpr int kFrameSize = 224;
inline constexpr int kPatchCount = 196;
inline constexpr int kEmbeddingSize = 512;
inline constexpr int kTextLength = 77;
inline constexpr int kVocabSize = 49408;
inline constexpr int kBeginText = 49406;
inline constexpr int kEndText = 49407;
inline constexpr std::size_t kMaxTextBytes = 4096;
inline constexpr std::size_t kMaxCandidates = 256;
inline constexpr std::size_t kFrameElements = 3U * kFrameSize * kFrameSize;

void prepare_frame(const internal::ImageView& frame, float* destination);

struct TextInput {
    std::array<std::int32_t, kTextLength> ids;
    std::int32_t eos_index;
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

} // namespace trtmc::x_clip
