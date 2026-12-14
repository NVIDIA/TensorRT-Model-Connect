/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string_view>
#include <unicode/regex.h>
#include <unordered_map>
#include <vector>

namespace trtmc::mra {

inline constexpr std::int32_t kBos = 0;
inline constexpr std::int32_t kPad = 1;
inline constexpr std::int32_t kEos = 2;
inline constexpr std::int32_t kMask = 50264;
inline constexpr std::size_t kVocabulary = 50265;

class Tokenizer {
  public:
    explicit Tokenizer(std::string_view json_bytes);
    std::vector<std::int32_t> encode(std::string_view text, std::size_t limit) const;

  private:
    struct Merge {
        std::size_t rank;
        std::int32_t result;
    };

    void encode_piece(std::string_view bytes, std::size_t limit,
                      std::vector<std::int32_t>& output) const;

    std::array<std::int32_t, 256> byte_tokens_{};
    std::unordered_map<std::uint64_t, Merge> merges_;
    std::unique_ptr<icu::RegexPattern> pretokenizer_;
    std::size_t longest_symbol_{0};
};

} // namespace trtmc::mra
