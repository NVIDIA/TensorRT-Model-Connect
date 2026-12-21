/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace trtmc::d1 {

// Thrown by Tokenizer::encode when a text needs more tokens than its limit.
class TokenBudgetExceeded final : public std::length_error {
  public:
    using std::length_error::length_error;
};

// The checkpoint's byte-level BPE tokenizer, `encode(text, add_special_tokens=False)`: added tokens
// are cut out first (leftmost, longest), the rest is split by the pinned regex, mapped to the
// byte-level alphabet and merged by rank. Loading refuses every tokenizer.json option it does not
// implement exactly.
class Tokenizer {
  public:
    explicit Tokenizer(std::string_view tokenizer_json);

    std::vector<std::int32_t> encode(std::string_view text) const;
    // The same, refusing a text that needs more than `limit` tokens as soon as it does.
    std::vector<std::int32_t> encode(std::string_view text, std::size_t limit) const;
    // The id of a vocabulary entry or added token, -1 when there is none.
    std::int32_t token_id(std::string_view token) const;
    // One past the largest id the tokenizer can produce.
    std::int32_t id_limit() const { return id_limit_; }
    // The most UTF-8 bytes a single token can represent.
    std::size_t longest_token_bytes() const { return longest_token_bytes_; }

  private:
    struct PairHash {
        std::size_t operator()(std::uint64_t key) const noexcept {
            return std::hash<std::uint64_t>{}(key);
        }
    };
    struct Merge {
        std::int32_t rank;
        std::int32_t result;
    };
    struct AddedToken {
        std::string content;
        std::int32_t id;
    };

    void encode_piece(std::string_view piece, std::vector<std::int32_t>& ids,
                      std::size_t limit) const;
    void encode_segment(std::string_view text, std::vector<std::int32_t>& ids,
                        std::size_t limit) const;

    std::unordered_map<std::string, std::int32_t> vocab_;
    std::unordered_map<std::uint64_t, Merge, PairHash> merges_;
    std::vector<AddedToken> added_; // longest first
    std::unordered_map<std::string, std::int32_t> added_ids_;
    std::array<bool, 256> added_first_bytes_{}; // bytes some added token starts with
    std::int32_t id_limit_{0};
    std::size_t longest_token_bytes_{1}; // the most bytes one token of any kind covers
};

// The pieces the pinned Split pre-tokenizer cuts `text` into (exposed for tests).
std::vector<std::string_view> split_pretokens(std::string_view text);

} // namespace trtmc::d1
