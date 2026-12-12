/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace trtmc::latte {

// T5 Unigram tokenizer matching the tokenizers JSON exported from Latte's
// SentencePiece model: added-token matching with optional lstrip/rstrip,
// WhitespaceSplit, always-prepended splitting Metaspace (U+2581), Unigram
// Viterbi segmentation with fused unknown runs, and appended </s>.
class T5Tokenizer {
  public:
    T5Tokenizer(const char* json, std::size_t size, std::int32_t vocab_limit = 0);

    // Token ids ending with </s>, without truncation or padding. Rejects invalid UTF-8.
    std::vector<std::int32_t> encode(std::string_view text) const;
    // Truncates to length - 1 tokens before </s>, then pads with <pad> to length.
    std::vector<std::int32_t> encode_padded(std::string_view text, std::size_t length,
                                            std::size_t& used) const;

  private:
    struct Node {
        std::unordered_map<unsigned char, std::int32_t> children;
        std::int32_t token{-1};
    };
    struct AddedToken {
        std::string content;
        std::int32_t id;
        bool lstrip{false};
        bool rstrip{false};
        bool single_word{false};
    };

    void insert(const std::string& piece, std::int32_t id);
    void encode_text(std::string_view text, std::vector<std::int32_t>& ids,
                     std::size_t limit) const;
    void encode_piece(std::string_view piece, std::vector<std::int32_t>& ids,
                      std::size_t limit) const;
    std::vector<std::int32_t> encode_limited(std::string_view text, std::size_t limit) const;

    std::vector<Node> trie_;
    std::vector<double> scores_;
    std::unordered_map<std::string, std::int32_t> ids_;
    std::vector<AddedToken> added_;
    std::int32_t unk_id_{2};
    std::int32_t eos_id_{1};
    std::int32_t pad_id_{0};
    double unk_score_{0.0};
};

} // namespace trtmc::latte
