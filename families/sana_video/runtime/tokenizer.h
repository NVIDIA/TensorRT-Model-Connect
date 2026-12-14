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
#include <utility>
#include <vector>

namespace trtmc::sana_video {

class Tokenizer {
  public:
    explicit Tokenizer(std::string_view json);
    std::vector<std::int32_t> encode(std::string_view raw) const;

  private:
    struct Merge {
        std::size_t rank;
        std::int32_t token;
    };

    void encode_piece(std::string_view text, std::vector<std::int32_t>& output) const;

    std::unordered_map<std::string, std::int32_t> vocab_;
    std::array<std::int32_t, 256> byte_tokens_{};
    std::unordered_map<std::uint64_t, Merge> merges_;
    std::vector<std::pair<std::string, std::int32_t>> special_;
};

std::string normalize_prompt(std::string_view text);

} // namespace trtmc::sana_video
