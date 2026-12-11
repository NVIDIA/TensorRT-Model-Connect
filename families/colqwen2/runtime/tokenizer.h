/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <nlohmann/json.hpp>
#include <string>
#include <unicode/regex.h>
#include <unordered_map>
#include <vector>

namespace trtmc::colqwen2 {
class Tokenizer {
  public:
    explicit Tokenizer(const nlohmann::json&);
    std::vector<std::int32_t> encode(const std::string&) const;
    std::vector<std::int32_t> encode_query(const std::string&) const;
    std::vector<std::int32_t> encode_document() const;
    std::pair<std::size_t, std::size_t> query_text_rows(const std::vector<std::int32_t>& ids) const;
    std::string decode(const std::vector<std::int32_t>&) const;

  private:
    std::array<std::string, 256> symbols_;
    std::array<std::int32_t, 256> bytes_{};
    std::map<UChar32, unsigned char> inverse_;
    std::unordered_map<std::string, std::int32_t> vocab_;
    std::unordered_map<std::uint64_t, std::pair<int, std::int32_t>> merges_;
    std::map<std::string, std::int32_t> added_;
    std::vector<std::string> pieces_;
    std::vector<bool> special_, added_id_;
    std::size_t query_suffix_rows_{};
    std::unique_ptr<icu::RegexPattern> pattern_;
};
} // namespace trtmc::colqwen2
