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
#include <unordered_map>
#include <utility>
#include <vector>

namespace trtmc::dory2 {

// Splits UTF-8 text into the byte spans matched by the Tekken Split regex
// (behavior "Isolated"). Throws std::invalid_argument on invalid UTF-8.
std::vector<std::pair<std::size_t, std::size_t>> tekken_pre_tokenize(std::string_view text);

// Pure C++ Tekken ByteLevel BPE tokenizer implementing the exact Dory2.0
// tokenizer.json contract with zero external dependencies.
class Tokenizer {
  public:
    static std::unique_ptr<Tokenizer> create(std::string_view json_text);

    std::vector<std::int32_t> encode(std::string_view text, std::size_t max_tokens) const;
    std::string decode(const std::vector<std::int32_t>& ids) const;

    std::int32_t max_id() const noexcept { return static_cast<std::int32_t>(vocab_size_ - 1); }
    std::int64_t vocab_size() const noexcept { return vocab_size_; }
    bool is_special(std::int32_t id) const noexcept;
    std::size_t max_token_bytes() const noexcept { return max_token_bytes_; }

  private:
    struct Merge {
        std::uint32_t rank;
        std::int32_t id;
    };
    struct TrieNode {
        std::unordered_map<unsigned char, std::int32_t> next;
        std::int32_t token{-1};
    };

    Tokenizer() = default;
    void encode_piece(std::string_view text, std::size_t begin, std::size_t end,
                      std::size_t max_tokens, std::vector<std::int32_t>& out) const;
    void encode_segment(std::string_view text, std::size_t begin, std::size_t end,
                        std::size_t max_tokens, std::vector<std::int32_t>& out) const;

    std::unordered_map<std::string, std::int32_t> vocab_;
    std::vector<std::string> id_to_token_;
    std::vector<bool> special_;
    std::vector<bool> literal_added_;
    std::unordered_map<std::uint64_t, Merge> merges_;
    std::int32_t byte_ids_[256]{};
    std::unordered_map<char32_t, unsigned char> char_to_byte_;
    std::vector<TrieNode> added_trie_;
    std::int64_t vocab_size_{0};
    std::size_t max_token_bytes_{1};
};

} // namespace trtmc::dory2
