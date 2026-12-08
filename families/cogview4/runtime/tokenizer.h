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

namespace trtmc::cogview4 {

// CogView4 GLM ByteLevel BPE tokenizer implementing Hugging Face tokenizers semantics:
// Split pre-tokenizer, ByteLevel encoding, ignore_merges, priority-queue merge ranking,
// exact added-token splitting, TemplateProcessing single-sequence special tokens,
// truncation at max_sequence_length, and left-padding to multiples of pad_multiple.
class GlmBpeTokenizer {
  public:
    GlmBpeTokenizer(const char* json_bytes, std::size_t json_size, std::int32_t vocab_limit);

    // Raw BPE + added-token encoding without post-processor template, bounded by max_tokens.
    std::vector<std::int32_t>
    encode_raw_truncated(std::string_view text, std::size_t max_tokens,
                         std::size_t* furthest_scanned_byte = nullptr) const;

    // Matches CogView4Pipeline._get_glm_embeds:
    //   1. Tokenize text (truncating body to max_sequence_length - fixed_template_tokens),
    //   2. Wrap with TemplateProcessing prefix and suffix special tokens,
    //   3. Left-pad with pad_token_id to a multiple of pad_multiple (at least pad_multiple).
    std::vector<std::int32_t> encode_prompt_padded(std::string_view text,
                                                   std::size_t max_sequence_length,
                                                   std::int32_t pad_token_id,
                                                   std::size_t pad_multiple = 16) const;

    static std::vector<std::string> pre_tokenize(std::string_view text);

    std::int32_t token_id(std::string_view token) const;
    std::int32_t total_vocab_size() const noexcept { return total_vocab_size_; }
    const std::vector<std::int32_t>& prefix_token_ids() const noexcept { return prefix_token_ids_; }
    const std::vector<std::int32_t>& suffix_token_ids() const noexcept { return suffix_token_ids_; }

  private:
    struct AddedToken {
        std::string content;
        std::int32_t id;
    };

    std::size_t encode_plain(std::string_view text, std::vector<std::int32_t>& out,
                             std::size_t max_tokens, std::size_t start_limit) const;
    void encode_bpe_piece(std::string_view piece, std::vector<std::int32_t>& out,
                          std::size_t max_tokens) const;

    std::unordered_map<std::string, std::int32_t> base_vocab_;
    std::unordered_map<std::string, std::int32_t> all_tokens_;
    std::unordered_map<std::uint64_t, std::pair<std::int32_t, std::int32_t>> merges_;
    std::vector<AddedToken> added_tokens_;
    std::vector<std::int32_t> prefix_token_ids_;
    std::vector<std::int32_t> suffix_token_ids_;
    std::vector<std::string> byte_to_unicode_;
    std::int32_t byte_token_ids_[256]{};
    bool ignore_merges_{false};
    std::int32_t total_vocab_size_{0};
};

} // namespace trtmc::cogview4
