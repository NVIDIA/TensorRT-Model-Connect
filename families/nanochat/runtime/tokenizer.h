/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <unicode/regex.h>
#include <unordered_map>
#include <vector>

namespace trtmc::nanochat {

inline constexpr std::int32_t kBosToken = 32759;
inline constexpr std::string_view kSplitPattern =
    R"('(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,2}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+)";
inline constexpr std::int32_t kVocabSize = 32768;

class Tokenizer {
  public:
    explicit Tokenizer(std::string_view json);
    std::vector<std::int32_t> encode(std::string_view text, std::size_t limit) const;
    std::string decode(const std::vector<std::int32_t>& ids) const;

  private:
    void merge(std::string_view piece, std::vector<std::int32_t>& ids, std::size_t limit) const;
    std::vector<std::string> pieces_;
    std::unordered_map<std::string, std::int32_t> ranks_;
    std::unique_ptr<icu::RegexPattern> pattern_;
    std::size_t longest_ = 1;
};

} // namespace trtmc::nanochat
