/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace trtmc::irodori_tts {

class UnigramTokenizer {
  public:
    UnigramTokenizer() = default;
    explicit UnigramTokenizer(std::string_view tokenizer_json);

    std::vector<std::int32_t> encode(std::string_view text, bool add_bos, std::int32_t bos_id,
                                     std::size_t max_tokens = 0) const;
    std::int32_t unk_id() const noexcept { return unk_id_; }
    std::size_t base_vocab_size() const noexcept { return base_vocab_size_; }
    std::size_t vocab_size() const noexcept { return vocab_size_; }
    bool has_byte_fallback() const noexcept { return has_byte_fallback_; }
    bool has_added_token(std::int32_t id) const noexcept;
    std::string_view added_token_content(std::int32_t id) const noexcept;

  private:
    struct TrieNode {
        std::vector<std::pair<unsigned char, std::uint32_t>> children;
        std::int32_t token_id = -1;
        double score = 0.0;
    };

    struct AddedToken {
        std::string content;
        std::int32_t id = -1;
    };

    void insert_piece(std::string_view piece, std::int32_t id, double score);
    void encode_segment(std::string_view segment, bool is_first, std::vector<std::int32_t>& out,
                        std::size_t max_tokens) const;
    void viterbi_encode(std::string_view text, std::vector<std::int32_t>& out,
                        std::size_t max_tokens) const;

    std::vector<TrieNode> trie_;
    std::vector<AddedToken> added_tokens_;
    std::array<std::int32_t, 256> byte_tokens_{};
    bool has_byte_fallback_ = false;
    std::string metaspace_replacement_ = "\xE2\x96\x81";
    std::string prepend_scheme_ = "never";
    bool metaspace_split_ = true;
    bool use_metaspace_ = false;
    std::int32_t unk_id_ = 0;
    double unk_score_ = -10.0;
    std::size_t base_vocab_size_ = 0;
    std::size_t vocab_size_ = 0;
};

} // namespace trtmc::irodori_tts
