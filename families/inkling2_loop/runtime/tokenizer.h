/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace trtmc::inkling2_loop {

class Tokenizer {
  public:
    Tokenizer(std::string_view serialized_json, std::int32_t vocab_limit);
    ~Tokenizer();

    Tokenizer(const Tokenizer&) = delete;
    Tokenizer& operator=(const Tokenizer&) = delete;

    // Encode plain text without matching any added tokens, enforcing max_tokens.
    std::vector<std::int32_t>
    encode_ordinary(std::string_view text,
                    std::size_t max_tokens = std::numeric_limits<std::size_t>::max()) const;

    // Encode chat payload text matching non-special added tokens while keeping special control
    // tokens literal (preventing chat-role injection).
    std::vector<std::int32_t>
    encode_chat_text(std::string_view text,
                     std::size_t max_tokens = std::numeric_limits<std::size_t>::max()) const;

    // Encode raw text while matching literal added tokens (matching Hugging Face tokenizer.json).
    std::vector<std::int32_t>
    encode_with_special(std::string_view text,
                        std::size_t max_tokens = std::numeric_limits<std::size_t>::max()) const;

    // Decode token IDs to UTF-8 text; optionally skips special tokens.
    std::string decode(const std::vector<std::int32_t>& ids, bool skip_special_tokens = true) const;

    std::int32_t vocab_size() const;
    std::int32_t added_token_id(std::string_view content) const;
    std::int32_t special_token_id(std::string_view content) const;
    bool is_special_token_id(std::int32_t id) const noexcept;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace trtmc::inkling2_loop
