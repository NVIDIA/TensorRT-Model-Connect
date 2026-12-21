/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "trtmc/runtime/span.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace trtmc::neomme {

struct EncodedToken {
    std::int32_t id{0};
    std::uint64_t byte_begin{0};
    std::uint64_t byte_end{0};
};

class NeoMMETokenizer {
  public:
    static NeoMMETokenizer from_json_bytes(const char* data, std::size_t size);

    std::vector<EncodedToken> encode(std::string_view text, std::size_t max_tokens) const;
    std::string decode(Span<const std::int32_t> ids, bool skip_special_tokens = true) const;

    std::int32_t vocab_entries() const noexcept {
        return static_cast<std::int32_t>(id_to_piece_.size());
    }
    std::int32_t token_id(std::string_view token) const;
    bool is_added_token(std::int32_t id) const noexcept {
        return id >= 0 && static_cast<std::size_t>(id) < id_is_added_.size() &&
               id_is_added_[static_cast<std::size_t>(id)];
    }

  private:
    struct AddedEntry {
        std::string content;
        std::int32_t id{0};
        bool special{true};
    };

    struct MergeResult {
        std::uint32_t rank{0};
        std::int32_t merged_id{0};
    };

    std::vector<EncodedToken> encode_plain_span(std::string_view full_text, std::size_t span_begin,
                                                std::size_t span_end,
                                                std::size_t remaining_budget) const;
    std::vector<EncodedToken> bpe_chunk(std::string_view full_text, std::size_t chunk_begin,
                                        std::size_t chunk_end) const;

    std::array<std::int32_t, 256> byte_to_token_id_{};
    std::array<std::vector<std::int32_t>, 256> byte_to_fallback_ids_{};
    std::int32_t unk_token_id_{-1};
    std::unordered_map<std::string, std::int32_t> token_to_id_;
    std::vector<std::string> id_to_piece_;
    std::vector<std::vector<std::uint8_t>> id_to_raw_bytes_;
    std::vector<bool> id_is_added_;
    std::vector<bool> id_is_special_;
    std::array<std::vector<AddedEntry>, 256> added_by_first_byte_{};
    std::unordered_map<std::uint64_t, MergeResult> merges_;
    std::size_t max_base_token_bytes_{1};
    std::size_t max_token_bytes_{1};
};

} // namespace trtmc::neomme
