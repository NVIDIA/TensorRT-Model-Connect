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

namespace trtmc::glm_image {

// GLM-Image ByteLevel BPE tokenizer implementing Hugging Face tokenizers semantics
// (Split pre-tokenizer, ByteLevel encoding, ignore_merges, priority-queue merges,
// and exact added-token handling). Rejects any other tokenizer.json structure.
class GlmBpeTokenizer {
  public:
    GlmBpeTokenizer(const char* json_bytes, std::size_t json_size, std::int32_t vocab_limit);

    // Encodes text within max_tokens; throws std::invalid_argument if exceeded.
    std::vector<std::int32_t> encode(std::string_view text, std::size_t max_tokens) const;

    // Exposes pre-tokenization pieces for unit testing against Hugging Face tokenizers.
    static std::vector<std::string> pre_tokenize(std::string_view text);

    std::int32_t token_id(std::string_view token) const;
    std::int32_t total_vocab_size() const noexcept { return total_vocab_size_; }

  private:
    struct AddedToken {
        std::string content;
        std::int32_t id;
    };

    void encode_plain(std::string_view text, std::vector<std::int32_t>& out,
                      std::size_t max_tokens) const;
    void encode_bpe_piece(std::string_view byte_level_piece, std::vector<std::int32_t>& out,
                          std::size_t max_tokens) const;

    std::unordered_map<std::string, std::int32_t> base_vocab_;
    std::unordered_map<std::string, std::int32_t> all_tokens_;
    std::unordered_map<std::uint64_t, std::pair<std::int32_t, std::int32_t>> merges_;
    std::vector<AddedToken> added_tokens_;
    std::vector<std::string> byte_to_unicode_;
    std::int32_t byte_token_ids_[256]{};
    bool ignore_merges_{false};
    std::int32_t total_vocab_size_{0};
};

} // namespace trtmc::glm_image
