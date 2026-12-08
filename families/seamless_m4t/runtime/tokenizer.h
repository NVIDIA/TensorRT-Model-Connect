/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <cstdint>
#include <map>
#include <memory>
#include <nlohmann/json.hpp>
#include <sentencepiece_processor.h>
#include <set>
#include <string>
#include <vector>
namespace trtmc::seamless_m4t {
class Tokenizer {
  public:
    Tokenizer(const std::string&, const nlohmann::json&);
    std::vector<std::int32_t> encode(const std::string&) const;
    std::vector<std::int32_t> encode_prompt(const std::string&, std::int32_t) const;
    std::string decode(const std::vector<std::int32_t>&) const;

  private:
    std::unique_ptr<sentencepiece::SentencePieceProcessor> processor_;
    std::map<std::string, std::int32_t> added_;
    std::set<std::int32_t> special_, stripped_;
};
} // namespace trtmc::seamless_m4t
