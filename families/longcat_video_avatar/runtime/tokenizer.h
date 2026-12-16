/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace trtmc::longcat_video_avatar {

struct TokenizedPrompt {
    std::vector<std::int32_t> ids;
    std::vector<float> attention_mask; // 1.0f for valid, 0.0f for pad
};

class Umt5UnigramTokenizer {
  public:
    static constexpr std::size_t kMaxPromptBytes = 65536U;
    static constexpr std::size_t kMaxAddedTokenBytes = 256U;
    static constexpr std::size_t kMaxViterbiTransitions = 8U * 1024U * 1024U;

    Umt5UnigramTokenizer(std::string_view tokenizer_json, std::int32_t eos_id, std::int32_t pad_id,
                         std::int32_t vocab_limit = 0);

    TokenizedPrompt encode(std::string_view prompt, std::int32_t max_length) const;

    static std::string clean_caption(std::string_view text, bool apply_nfkc = false);

  private:
    struct Piece {
        std::string text;
        double score{0.0};
    };

    struct TrieNode {
        std::int32_t token_id{-1};
        std::vector<std::pair<unsigned char, std::uint32_t>> edges;
    };

    std::vector<std::int32_t> encode_unigram_viterbi(const std::string& normalized,
                                                     std::size_t& transitions) const;

    std::vector<Piece> vocab_;
    std::vector<TrieNode> trie_;
    std::vector<TrieNode> special_trie_;
    std::int32_t unk_id_{2};
    std::int32_t eos_id_{1};
    std::int32_t pad_id_{0};
    std::int32_t vocab_limit_{0};
    bool split_on_space_{true};
    bool apply_nfkc_{false};
    bool replace_multi_space_{false};
    double unk_penalty_{-20.0};
};

} // namespace trtmc::longcat_video_avatar
