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

namespace trtmc::omnigen {

class Tokenizer {
  public:
    explicit Tokenizer(std::string_view json);
    std::vector<std::int32_t> encode(std::string_view text) const;

  private:
    struct AddedToken {
        std::string content;
        std::int32_t id;
        bool strip_after;
    };
    struct Merge {
        std::size_t rank;
        std::int32_t result;
    };
    void encode_fragment(std::string_view text, std::vector<std::int32_t>& out) const;
    const AddedToken* find_added(std::string_view text) const;

    std::unordered_map<std::string, std::int32_t> vocabulary_;
    std::unordered_map<std::uint32_t, Merge> merges_;
    std::array<std::int32_t, 256> byte_ids_{};
    std::vector<AddedToken> added_;
};

} // namespace trtmc::omnigen
