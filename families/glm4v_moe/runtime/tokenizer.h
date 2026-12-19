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

namespace trtmc::glm4v_moe {
class Tokenizer {
  public:
    explicit Tokenizer(const nlohmann::json&);
    std::vector<std::int32_t> encode(const std::string&) const;
    std::vector<std::int32_t> encode_prompt(const std::string&, bool chat = false,
                                            const std::string& system = {},
                                            bool thinking = true) const;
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
    std::unique_ptr<icu::RegexPattern> pattern_;
};
} // namespace trtmc::glm4v_moe
