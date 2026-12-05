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
#include <set>
#include <string>
#include <unicode/regex.h>
#include <unordered_map>
#include <vector>

namespace trtmc::pe_audio_video {
class Tokenizer {
  public:
    explicit Tokenizer(const nlohmann::json&);
    std::vector<std::int32_t> encode(const std::string&) const;

  private:
    std::array<std::string, 256> symbols_;
    std::array<std::int32_t, 256> bytes_{};
    std::unordered_map<std::string, std::int32_t> vocab_;
    std::unordered_map<std::uint64_t, std::pair<int, std::int32_t>> merges_;
    std::map<std::string, std::int32_t> added_, normalized_;
    std::set<std::string> left_strip_;
    std::unique_ptr<icu::RegexPattern> pattern_;
};
} // namespace trtmc::pe_audio_video
