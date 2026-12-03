/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace trtmc::eurobert {

// Byte ranges of the EuroBERT pre-tokenizer pieces in a valid UTF-8 segment.
std::vector<std::pair<std::size_t, std::size_t>> split_text(std::string_view text);

// Byte-level BPE with the EuroBERT single-sequence template (trailing EOS).
class Tokenizer {
  public:
    static Tokenizer from_json(std::string_view tokenizer_json);

    std::vector<std::int32_t>
    encode(std::string_view text,
           std::size_t limit = std::numeric_limits<std::size_t>::max()) const;
    std::size_t vocabulary_size() const noexcept { return mVocabularySize; }

  private:
    void encode_piece(std::string_view piece, std::vector<std::int32_t>& ids,
                      std::size_t limit) const;
    void encode_segment(std::string_view segment, std::vector<std::int32_t>& ids,
                        std::size_t limit) const;

    std::unordered_map<std::string, std::int32_t> mVocab;
    std::unordered_map<std::string, std::int32_t> mMergeRanks; // key: left + '\0' + right
    struct AddedToken {
        std::string content;
        std::int32_t id;
        bool strip_left;
    };
    std::vector<AddedToken> mAddedTokens;
    std::size_t mVocabularySize{0};
    std::size_t mMaxTokenBytes{1};
    std::size_t mMaxInputBytesPerToken{1};
    std::int32_t mEos{0};
    bool mHasWhitespacePrefixedTokens{false};
    bool mHasLeftStripTokens{false};
};

} // namespace trtmc::eurobert
