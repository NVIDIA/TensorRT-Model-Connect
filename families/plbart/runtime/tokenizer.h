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
#include <unordered_set>
#include <vector>

namespace trtmc::plbart {

class Tokenizer {
  public:
    Tokenizer(std::string_view json_text, std::int32_t model_vocab_size);
    ~Tokenizer();
    Tokenizer(Tokenizer&&) noexcept;
    Tokenizer& operator=(Tokenizer&&) noexcept;

    std::vector<std::int32_t> encode(std::string_view text, std::size_t capacity) const;
    std::string decode(const std::vector<std::int32_t>& ids, bool skip_special_tokens = true) const;

    std::int32_t vocab_size() const noexcept { return vocab_size_; }

  private:
    struct PrecompiledNormalizer;
    struct SpecialTrieNode {
        std::unordered_map<unsigned char, std::size_t> children;
        std::int32_t token_id = -1;
    };

    std::string normalize_chunk(std::string_view chunk) const;
    void encode_bpe_chunk(std::string_view chunk, std::size_t max_tokens,
                          std::vector<std::int32_t>& out) const;
    static std::string clean_up_tokenization(std::string text);

    std::int32_t fairseq_offset_ = 1;
    std::int32_t vocab_size_ = 0;
    std::int32_t unk_token_id_ = 3;
    bool add_dummy_prefix_ = true;
    bool remove_extra_whitespaces_ = true;
    bool escape_whitespaces_ = true;
    bool clean_up_tokenization_spaces_ = true;

    std::unique_ptr<PrecompiledNormalizer> normalizer_;
    std::vector<std::string> sp_pieces_;
    std::unordered_map<std::string, std::pair<std::int32_t, float>> normal_vocab_;
    std::unordered_map<std::int32_t, std::string> special_id_to_token_;
    std::unordered_set<std::int32_t> special_ids_;
    std::vector<std::int32_t> suffix_tokens_;
    std::vector<SpecialTrieNode> special_trie_;
};

} // namespace trtmc::plbart
