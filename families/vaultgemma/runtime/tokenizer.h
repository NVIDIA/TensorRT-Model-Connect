/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace trtmc::vaultgemma {

class Tokenizer {
  public:
    using Id = std::int32_t;

    Tokenizer(std::string_view serialized, Id vocab, Id bos);
    Tokenizer(const Tokenizer&) = delete;
    Tokenizer& operator=(const Tokenizer&) = delete;
    Id vocab_size() const { return static_cast<Id>(pieces_.size()); }
    std::vector<Id> encode(std::string_view text, std::size_t budget) const;
    std::string decode(const std::vector<Id>& ids) const;

  private:
    struct Merge {
        Id rank;
        Id result;
    };

    void encode_span(std::string_view text, std::vector<Id>& output, std::size_t budget) const;
    Id match_added(std::string_view text) const;

    std::vector<std::string> pieces_;
    std::unordered_map<std::string_view, Id> piece_ids_;
    std::unordered_map<std::uint64_t, Merge> merges_;
    std::array<std::vector<Id>, 256> added_;
    std::array<Id, 256> bytes_;
    std::vector<bool> special_;
    std::vector<int> byte_values_;
    std::size_t max_piece_bytes_{0};
    Id bos_;
};

} // namespace trtmc::vaultgemma
