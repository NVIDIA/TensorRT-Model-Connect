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

namespace trtmc::lumina2 {

struct TokenizedPrompt {
    std::vector<std::int32_t> ids;
    std::int32_t length;
};

class Tokenizer {
  public:
    explicit Tokenizer(std::string_view json);
    TokenizedPrompt encode(std::string_view prompt, std::size_t length) const;

  private:
    struct Merge {
        std::size_t rank;
        std::int32_t result;
    };

    void append_segment(std::string_view text, std::vector<std::int32_t>& ids,
                        std::size_t limit) const;

    std::unordered_map<std::string, std::int32_t> vocab_;
    std::unordered_map<std::uint64_t, Merge> merges_;
    std::array<std::vector<std::pair<std::string, std::int32_t>>, 256> added_;
    std::array<std::int32_t, 256> bytes_{};
};

} // namespace trtmc::lumina2
