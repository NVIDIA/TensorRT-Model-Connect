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

namespace trtmc::recurrent_gemma {

class Tokenizer {
  public:
    Tokenizer(std::string_view bytes, std::int32_t vocab, std::int32_t bos, std::int32_t eos,
              std::int32_t pad);
    std::vector<std::int32_t> encode(std::string_view text, bool chat) const;
    std::string decode(const std::vector<std::int32_t>& ids) const;

  private:
    void append(std::string_view text, std::vector<std::int32_t>& ids) const;
    sentencepiece::SentencePieceProcessor processor_;
    std::int32_t bos_;
    std::int32_t eos_;
    std::int32_t pad_;
    std::int32_t unk_;
    std::int32_t start_;
    std::int32_t end_;
};

} // namespace trtmc::recurrent_gemma
