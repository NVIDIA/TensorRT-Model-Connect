/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <cstdint>
#include <memory>
#include <sentencepiece_processor.h>
#include <string>
#include <vector>

namespace trtmc::llava_next_video {
class Tokenizer {
  public:
    explicit Tokenizer(const std::string& model);
    std::vector<std::int32_t> encode_prompt(const std::string&) const;
    std::string decode(const std::vector<std::int32_t>&) const;

  private:
    std::unique_ptr<sentencepiece::SentencePieceProcessor> processor_;
};
} // namespace trtmc::llava_next_video
