/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace trtmc::kandinsky3 {

inline constexpr int kTokenLimit = 128;
inline constexpr int kVocabularySize = 32128;

class ITokenizer {
  public:
    virtual ~ITokenizer() = default;
    virtual std::vector<std::int32_t> encode(const std::string& text) const = 0;
    virtual std::int32_t id_for_token(std::string_view token) const = 0;
};

struct PromptTokens {
    std::vector<std::int32_t> ids;
    std::vector<std::int32_t> mask;
};

PromptTokens tokenize_prompt(const ITokenizer& tokenizer, std::string_view prompt);

std::unique_ptr<ITokenizer> CreateUnigramTokenizer(const char* data, std::size_t size,
                                                   std::size_t vocabulary_limit);

} // namespace trtmc::kandinsky3
