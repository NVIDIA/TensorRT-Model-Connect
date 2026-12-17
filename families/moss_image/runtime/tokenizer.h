/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace trtmc::moss_image {

std::string format_chat_prompt(std::string_view prompt);

class Qwen3BpeTokenizer {
  public:
    Qwen3BpeTokenizer(std::string_view tokenizer_json, int32_t vocab_limit);
    ~Qwen3BpeTokenizer();
    Qwen3BpeTokenizer(Qwen3BpeTokenizer&&) noexcept;
    Qwen3BpeTokenizer& operator=(Qwen3BpeTokenizer&&) noexcept;

    std::vector<int32_t> encode(std::string_view text) const;
    std::vector<int32_t> encode_chat_prompt(std::string_view prompt, std::size_t max_length) const;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace trtmc::moss_image
