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
#include <vector>

namespace trtmc::video_llava {

class Tokenizer {
  public:
    Tokenizer(std::string_view json, int32_t max_vocab_size);

    std::vector<int32_t> encode(std::string_view text) const;
    std::string decode(const std::vector<int32_t>& ids) const;
    int32_t id_for_token(std::string_view token) const;
    bool is_special(int32_t id) const;
    int32_t vocab_size() const { return static_cast<int32_t>(tokens_.size()); }
    int32_t bos_id() const { return bos_id_; }
    const std::vector<std::string>& special_tokens() const { return special_tokens_; }

  private:
    struct Rule {
        std::size_t rank;
        int32_t result;
    };

    void encode_piece(std::string_view text, bool at_start, std::vector<int32_t>& out) const;

    std::vector<std::string> tokens_;
    std::vector<bool> special_ids_;
    std::vector<std::string> special_tokens_;
    std::unordered_map<std::string, int32_t> ids_;
    std::unordered_map<int32_t, char> fallback_bytes_;
    std::unordered_map<uint64_t, Rule> merges_;
    std::array<int32_t, 256> byte_ids_{};
    int32_t bos_id_{-1};
};

} // namespace trtmc::video_llava
