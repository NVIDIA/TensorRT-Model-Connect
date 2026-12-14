/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>
#include <sentencepiece_processor.h>
#include <string>
#include <string_view>
#include <vector>

namespace trtmc::persimmon {
class Tokenizer {
  public:
    Tokenizer(std::string_view model, int32_t vocab, int32_t bos);
    std::vector<int32_t> encode(std::string_view text, size_t budget) const;
    std::string decode(const std::vector<int32_t>& ids) const;

  private:
    sentencepiece::SentencePieceProcessor processor_;
    int32_t bos_;
};
} // namespace trtmc::persimmon
