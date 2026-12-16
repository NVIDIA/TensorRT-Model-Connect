/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace trtmc::glm4_moe {

// Byte-level BPE for GLM-4 MoE tokenizer.json: encode() matches added tokens
// literally before base BPE; decode() skips special tokens and applies
// ByteLevel conversion to non-special added tokens.
class Tokenizer {
  public:
    explicit Tokenizer(std::string_view serialized);
    ~Tokenizer();
    Tokenizer(const Tokenizer&) = delete;
    Tokenizer& operator=(const Tokenizer&) = delete;

    std::vector<std::int32_t> encode(std::string_view text, std::size_t max_tokens) const;
    std::string decode(const std::vector<std::int32_t>& ids) const;
    std::int32_t vocab_size() const;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace trtmc::glm4_moe
