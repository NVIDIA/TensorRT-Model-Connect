/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <array>
#include <cstdint>
#include <memory>
#include <nlohmann/json.hpp>
#include <string>
#include <unicode/regex.h>
#include <unordered_map>
#include <vector>
namespace trtmc::hunyuan_video {
class ClipTokenizer {
  public:
    ClipTokenizer(const nlohmann::json&, const nlohmann::json&);
    std::vector<std::int32_t> encode(const std::string&) const;

  private:
    std::string unescape(const std::string&) const;
    std::string clean(const std::string&) const;
    std::array<std::string, 256> symbols_;
    std::unordered_map<std::string, std::int32_t> vocab_;
    std::unordered_map<std::string, std::string> entities_;
    std::unordered_map<std::uint64_t, std::pair<int, std::int32_t>> merges_;
    std::unique_ptr<icu::RegexPattern> pattern_;
};
std::string llama_prompt(const std::string&);
} // namespace trtmc::hunyuan_video
