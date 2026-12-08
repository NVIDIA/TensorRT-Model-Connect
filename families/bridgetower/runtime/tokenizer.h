/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string_view>
#include <vector>

namespace trtmc::bridgetower {

class Tokenizer {
  public:
    explicit Tokenizer(std::string_view serialized_json);
    ~Tokenizer();
    Tokenizer(const Tokenizer&) = delete;
    Tokenizer& operator=(const Tokenizer&) = delete;

    // Encodes UTF-8 text into RoBERTa token IDs wrapped with [cls_id, ..., sep_id].
    // Rejects invalid UTF-8 and prompts that exceed max_tokens.
    std::vector<std::int32_t> encode(std::string_view text, std::size_t max_tokens) const;

    std::int32_t vocab_size() const noexcept;
    std::int32_t cls_id() const noexcept;
    std::int32_t sep_id() const noexcept;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Matches RobertaEmbeddings.create_position_ids_from_input_ids.
std::vector<std::int32_t> make_position_ids(const std::vector<std::int32_t>& input_ids,
                                            std::int32_t pad_token_id);

} // namespace trtmc::bridgetower
