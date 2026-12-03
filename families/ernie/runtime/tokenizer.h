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
#include <vector>

namespace trtmc::ernie {

struct NormalizerConfig {
    bool clean_text{true};
    bool handle_chinese_chars{true};
    bool lowercase{true};
    bool strip_accents{true};
};

class WordPieceTokenizer {
  public:
    static std::shared_ptr<const WordPieceTokenizer>
    load(const char* json_data, std::size_t json_size, std::int32_t model_vocab_size);

    // Encode UTF-8 text with [CLS] ... [SEP] framing and enforce max_tokens during tokenization.
    std::vector<std::int32_t> encode(std::string_view text, std::size_t max_tokens) const;

    std::int32_t cls_token_id() const noexcept { return cls_id_; }
    std::int32_t sep_token_id() const noexcept { return sep_id_; }
    std::int32_t unk_token_id() const noexcept { return unk_id_; }
    std::int32_t model_vocab_size() const noexcept { return model_vocab_size_; }

  private:
    struct AddedToken {
        std::string content;
        std::int32_t id{-1};
    };

    void encode_segment(std::string_view segment, std::size_t max_body_tokens,
                        std::vector<std::int32_t>& out) const;
    void tokenize_word(std::string_view word, std::size_t max_body_tokens,
                       std::vector<std::int32_t>& out) const;

    std::unordered_map<std::string, std::int32_t> token_to_id_;
    std::vector<AddedToken> raw_added_tokens_;
    std::string continuing_prefix_{"##"};
    std::int32_t max_input_chars_per_word_{100};
    std::int32_t model_vocab_size_{0};
    std::int32_t cls_id_{-1};
    std::int32_t sep_id_{-1};
    std::int32_t unk_id_{-1};
    NormalizerConfig norm_;
};

} // namespace trtmc::ernie
