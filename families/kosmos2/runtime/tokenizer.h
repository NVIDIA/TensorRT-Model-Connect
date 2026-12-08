/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <cstdint>
#include <memory>
#include <nlohmann/json.hpp>
#include <sentencepiece_processor.h>
#include <string>
#include <vector>

namespace trtmc::kosmos2 {
class Tokenizer {
  public:
    Tokenizer(const std::string& normalizer, const std::string& encoder,
              const nlohmann::json& description, int capacity, int latent_queries);
    std::vector<std::int32_t> encode_prompt(const std::string&) const;
    std::string decode(const std::vector<std::int32_t>&) const;

  private:
    struct Added {
        std::string text;
        int id;
        bool normalized, special, lstrip, rstrip;
    };
    std::vector<std::int32_t> encode(const std::string&) const;
    void normalized(const std::string&, std::vector<std::int32_t>&) const;
    void pieces(const std::string&, std::vector<std::int32_t>&) const;
    std::vector<Added> added_;
    std::vector<std::string> vocabulary_;
    std::vector<bool> special_;
    std::unique_ptr<sentencepiece::SentencePieceProcessor> normalizer_, encoder_;
    int capacity_, latent_;
};
} // namespace trtmc::kosmos2
