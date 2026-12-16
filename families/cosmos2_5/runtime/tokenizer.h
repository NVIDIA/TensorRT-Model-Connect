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

namespace trtmc::cosmos2_5 {

class Tokenizer {
  public:
    explicit Tokenizer(std::string_view tokenizer_json);
    ~Tokenizer();
    std::vector<std::int32_t> encode_prompt(std::string_view prompt) const;
    std::vector<std::int32_t> encode_text(std::string_view text, std::size_t max_tokens) const;
    std::string decode_token(std::int32_t id) const;

  private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace trtmc::cosmos2_5
