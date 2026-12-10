/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

// DeepSeek-V4 ByteLevel BPE tokenizer matching tokenizer.json.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace trtmc::deepseek_v4 {

class Tokenizer {
  public:
    static std::unique_ptr<Tokenizer> create(std::string_view tokenizer_json);
    ~Tokenizer();
    Tokenizer(const Tokenizer&) = delete;
    Tokenizer& operator=(const Tokenizer&) = delete;

    std::vector<std::int32_t> encode(std::string_view text, bool add_special_tokens,
                                     std::size_t max_tokens = SIZE_MAX) const;
    std::size_t max_text_bytes(std::size_t max_tokens) const;
    std::int32_t max_id() const;
    std::string decode(const std::vector<std::int32_t>& ids) const;
    std::int32_t id_for_token(std::string_view token) const;

  private:
    struct State;
    explicit Tokenizer(std::unique_ptr<State> state);
    std::unique_ptr<State> state_;
};

std::vector<std::string> pre_tokenize(std::string_view text);

} // namespace trtmc::deepseek_v4
