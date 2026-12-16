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

namespace trtmc::t5gemma {

class Tokenizer {
  public:
    Tokenizer(std::string_view json, std::int32_t vocab_size);

    std::vector<std::int32_t> encode(std::string_view text, std::size_t limit) const;
    std::string decode(const std::vector<std::int32_t>& ids) const;

  private:
    struct Merge {
        std::size_t rank;
        std::int32_t token;
    };

    void encode_segment(std::string_view text, std::vector<std::int32_t>& output) const;
    std::string_view added_at(std::string_view remaining) const;
    void read_vocabulary(const std::unordered_map<std::string, std::int32_t>& vocab);

    std::unordered_map<std::string, std::int32_t> vocab_;
    std::vector<std::string> tokens_;
    std::vector<bool> special_;
    std::vector<int> token_bytes_;
    std::array<std::int32_t, 256> byte_ids_{};
    std::array<std::vector<std::string>, 256> added_;
    std::unordered_map<std::uint64_t, Merge> merges_;
    std::size_t longest_token_ = 1;
};

} // namespace trtmc::t5gemma
