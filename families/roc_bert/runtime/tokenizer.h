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

namespace trtmc::roc_bert {

struct EncodedTriplet {
    std::vector<std::int32_t> input_ids;
    std::vector<std::int32_t> input_shape_ids;
    std::vector<std::int32_t> input_pronunciation_ids;
    std::vector<std::int32_t> attention_mask;
    std::int32_t has_aux_ids{1};
};

class RoCBertTokenizer {
  public:
    static std::shared_ptr<const RoCBertTokenizer>
    load(const char* json_data, std::size_t json_size, std::int32_t expected_vocab_size,
         std::int32_t expected_shape_vocab_size, std::int32_t expected_pronunciation_vocab_size);

    EncodedTriplet encode(std::string_view text, std::size_t max_tokens,
                          std::size_t* processed_pieces = nullptr,
                          std::size_t* scanned_trie_bytes = nullptr) const;

    std::int32_t vocab_size() const noexcept { return vocab_size_; }
    std::int32_t shape_vocab_size() const noexcept { return shape_vocab_size_; }
    std::int32_t pronunciation_vocab_size() const noexcept { return pronunciation_vocab_size_; }
    std::int32_t pad_token_id() const noexcept { return pad_token_id_; }
    std::int32_t unk_token_id() const noexcept { return unk_token_id_; }
    std::int32_t cls_token_id() const noexcept { return cls_token_id_; }
    std::int32_t sep_token_id() const noexcept { return sep_token_id_; }
    std::int32_t mask_token_id() const noexcept { return mask_token_id_; }
    std::int32_t shape_unk_id() const noexcept { return shape_unk_id_; }
    std::int32_t pronunciation_unk_id() const noexcept { return pronunciation_unk_id_; }

  private:
    RoCBertTokenizer() = default;

    void append_token(std::string_view token, std::size_t max_body_tokens, EncodedTriplet& out,
                      std::size_t* processed_pieces) const;
    void emit_basic_piece(std::string_view piece, std::size_t max_body_tokens, EncodedTriplet& out,
                          std::size_t* processed_pieces) const;
    void wordpiece_tokenize(std::string_view word, std::size_t max_body_tokens, EncodedTriplet& out,
                            std::size_t* processed_pieces) const;
    void basic_tokenize_token(const std::string& raw_word,
                              const std::unordered_set<std::string>& active_never_split,
                              std::size_t max_body_tokens, EncodedTriplet& out,
                              std::size_t* processed_pieces) const;
    void encode_segment(std::string_view segment, std::size_t max_body_tokens, EncodedTriplet& out,
                        std::size_t* processed_pieces) const;

    std::int32_t vocab_size_{0};
    std::int32_t shape_vocab_size_{0};
    std::int32_t pronunciation_vocab_size_{0};
    std::int32_t pad_token_id_{0};
    std::int32_t unk_token_id_{0};
    std::int32_t cls_token_id_{0};
    std::int32_t sep_token_id_{0};
    std::int32_t mask_token_id_{0};
    std::int32_t shape_unk_id_{0};
    std::int32_t pronunciation_unk_id_{0};
    std::int32_t max_input_chars_per_word_{100};

    bool do_basic_tokenize_{true};
    bool do_lower_case_{true};
    bool tokenize_chinese_chars_{true};
    bool strip_accents_{true};

    std::unordered_map<std::string, std::int32_t> vocab_;
    std::unordered_map<std::string, std::int32_t> word_shape_;
    std::unordered_map<std::string, std::int32_t> word_pronunciation_;
    std::vector<std::string> special_tokens_;
    std::unordered_set<std::string> basic_never_split_;
    std::unordered_set<std::string> all_never_split_;
    std::size_t max_protected_punc_count_{0};
};

} // namespace trtmc::roc_bert
