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
#include <string>
#include <vector>
namespace trtmc::audioldm2 {
class T5Tokenizer {
  public:
    T5Tokenizer(const std::string&, const nlohmann::json&);
    std::vector<std::int32_t> encode(const std::string&) const;

  private:
    std::unique_ptr<sentencepiece::SentencePieceProcessor> processor_;
    std::map<std::string, std::int32_t> added_;
};
} // namespace trtmc::audioldm2
