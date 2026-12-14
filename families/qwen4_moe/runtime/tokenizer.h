/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace trtmc::qwen4_moe {

class Tokenizer {
  public:
    Tokenizer(std::string_view serialized_json, std::int32_t vocab_limit);
    ~Tokenizer();

    Tokenizer(const Tokenizer&) = delete;
    Tokenizer& operator=(const Tokenizer&) = delete;

    // Encode plain user/data text without matching added/special tokens (anti-injection).
    std::vector<std::int32_t> encode_ordinary(std::string_view text) const;

    // Encode scaffolding text while recognizing added/special control tokens.
    std::vector<std::int32_t> encode_with_special(std::string_view text) const;

    // Decode token IDs to UTF-8 text; optionally skips special tokens.
    std::string decode(const std::vector<std::int32_t>& ids, bool skip_special_tokens = true) const;

    std::int32_t vocab_size() const;
    std::int32_t added_token_id(std::string_view content) const;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace trtmc::qwen4_moe
