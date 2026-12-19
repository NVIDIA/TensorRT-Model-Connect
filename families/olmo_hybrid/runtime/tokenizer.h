/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

// Olmo Hybrid byte-level BPE tokenizer.
//
// Matches added tokens first. Other text uses the checkpoint's inverted
// word Split, ByteLevel encoding without an additional regex, and ranked
// BPE merges. Decoding skips special tokens.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace trtmc::olmo_hybrid {

class Tokenizer {
  public:
    static std::unique_ptr<Tokenizer> create(std::string_view tokenizer_json);
    ~Tokenizer();
    Tokenizer(const Tokenizer&) = delete;
    Tokenizer& operator=(const Tokenizer&) = delete;

    // Throws before emitting any token beyond max_tokens.
    std::vector<std::int32_t> encode(std::string_view text,
                                     std::size_t max_tokens = SIZE_MAX) const;
    // The longest text that can encode to at most max_tokens ids: no token covers more input bytes
    // than the longest vocabulary or added token.
    std::size_t max_text_bytes(std::size_t max_tokens) const;
    // The largest vocabulary or added token ID.
    std::int32_t max_id() const;
    bool is_special(std::int32_t id) const;
    // Skips special tokens, as HF decode(skip_special_tokens=True).
    std::string decode(const std::vector<std::int32_t>& ids) const;
    // -1 when the token is not in the vocabulary.
    std::int32_t id_for_token(std::string_view token) const;

  private:
    struct State;
    explicit Tokenizer(std::unique_ptr<State> state);
    std::unique_ptr<State> state_;
};

// Pre-tokenizer pieces of one segment without added tokens (exposed for tests).
std::vector<std::string> pre_tokenize(std::string_view text);

} // namespace trtmc::olmo_hybrid
