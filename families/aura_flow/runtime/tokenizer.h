/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <array>
#include <cstdint>
#include <map>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace trtmc::aura_flow {

struct TokenizedPrompt {
    std::vector<std::int32_t> ids;
    std::vector<std::int32_t> mask;
};

class Tokenizer {
  public:
    Tokenizer(std::string_view json, std::int32_t embedding_rows);
    TokenizedPrompt encode(std::string_view text, std::size_t length) const;

  private:
    struct Merge {
        std::size_t rank;
        std::int32_t id;
    };

    void encode_segment(std::string_view text, bool at_start, std::vector<std::int32_t>& ids) const;

    std::map<std::string, std::int32_t, std::less<>> vocabulary_;
    std::map<std::string, std::int32_t, std::less<>> special_;
    std::map<std::pair<std::int32_t, std::int32_t>, Merge> merges_;
    std::array<std::int32_t, 256> bytes_{};
};

} // namespace trtmc::aura_flow
