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

namespace trtmc::zamba2 {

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
    struct AddedToken {
        std::string content;
        std::int32_t id;
        bool special;
    };

    void encode_bpe_segment(std::string_view segment, std::vector<std::int32_t>& out,
                            std::size_t max_tokens) const;

    std::unordered_map<std::string, std::int32_t> base_vocab_;
    std::vector<std::string> id_to_token_;
    std::vector<bool> is_special_;
    std::vector<std::int16_t> token_byte_value_;
    std::array<std::int32_t, 256> byte_token_ids_{};
    std::unordered_map<std::uint64_t, std::pair<std::int32_t, std::int32_t>> merges_;
    std::vector<AddedToken> added_tokens_;
    std::size_t max_token_bytes_ = 1;
    std::int32_t bos_id_ = 0;
};

} // namespace trtmc::zamba2
