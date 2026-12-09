/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/roformer/runtime/config.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace trtmc::roformer {

class SmilesSpeTokenizer {
  public:
    static std::unique_ptr<SmilesSpeTokenizer>
    create(std::string_view vocab_data, std::string_view splits_data, const RuntimeConfig& config);

    std::size_t vocab_size() const noexcept { return id_to_token_.size(); }

    // Tokenize UTF-8 SMILES text with SMILES_SPE_Tokenizer semantics and frame as [CLS] ... [SEP].
    std::vector<std::int32_t> encode_framed(std::string_view text,
                                            std::size_t max_sequence_length) const;

  private:
    SmilesSpeTokenizer(std::vector<std::string> id_to_token,
                       std::unordered_map<std::string, std::int32_t> token_to_id,
                       std::unordered_map<std::string, int> pair_ranks, std::size_t max_merge_span,
                       RuntimeConfig config);

    void append_spe_segment_ids(std::string_view segment, std::size_t max_sequence_length,
                                std::vector<std::int32_t>& ids) const;

    std::vector<std::string> id_to_token_;
    std::unordered_map<std::string, std::int32_t> token_to_id_;
    // Key encoded as left + '\x1f' + right (neither side contains ASCII whitespace or control
    // bytes).
    std::unordered_map<std::string, int> pair_ranks_;
    std::size_t max_merge_span_{1};
    RuntimeConfig config_;
};

} // namespace trtmc::roformer
