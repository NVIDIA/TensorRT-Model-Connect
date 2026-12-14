/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace trtmc::zamba {

class Tokenizer {
  public:
    Tokenizer(std::string_view json_text, std::int32_t model_vocab_size, std::int32_t expected_bos);

    std::vector<std::int32_t> encode(std::string_view text, std::size_t max_tokens,
                                     bool add_special_tokens = true) const;
    std::string decode(const std::vector<std::int32_t>& ids, bool skip_special_tokens = true) const;

    std::int32_t vocab_size() const noexcept {
        return static_cast<std::int32_t>(id_to_token_.size());
    }
    std::int32_t bos_id() const noexcept { return bos_id_; }

  private:
    using AddedTokenIndex = std::uint32_t;
    struct AddedTokenNode {
        AddedTokenIndex first_child = 0;
        AddedTokenIndex next_sibling = 0;
        AddedTokenIndex failure = 0;
        std::int32_t match_id = -1;
        unsigned char byte = 0;
    };
    static_assert(sizeof(AddedTokenNode) <= 20, "Added-token nodes must remain compact");

    AddedTokenIndex find_added_edge(AddedTokenIndex node, unsigned char byte) const;
    AddedTokenIndex advance_added_match(AddedTokenIndex node, unsigned char byte) const;
    void index_added_token(std::string_view content, std::int32_t id);
    void build_added_failure_links();
    void find_added_matches(std::string_view text, std::vector<std::int32_t>& matches) const;

    void encode_bpe_segment(std::string_view segment, std::vector<std::int32_t>& out,
                            std::size_t max_tokens) const;

    std::unordered_map<std::string, std::int32_t> base_vocab_;
    std::vector<std::string> id_to_token_;
    std::vector<bool> is_special_;
    std::vector<std::int16_t> token_byte_value_;
    std::array<std::int32_t, 256> byte_token_ids_{};
    std::unordered_map<std::uint64_t, std::pair<std::int32_t, std::int32_t>> merges_;
    std::vector<AddedTokenNode> added_token_trie_;
    std::size_t max_token_bytes_ = 1;
    std::size_t max_added_token_bytes_ = 0;
    std::int32_t bos_id_ = 0;
};

} // namespace trtmc::zamba
