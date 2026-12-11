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

namespace trtmc::modernvbert {

inline constexpr std::size_t kMaxRequestTextBytes = 1024U * 1024U;
// Leave enough space for the largest image prompt that the family generates.
inline constexpr std::size_t kMaxTokenizerInputBytes = kMaxRequestTextBytes + 16U * 1024U;

class Tokenizer {
  public:
    explicit Tokenizer(std::string_view serialized_json);
    ~Tokenizer();
    Tokenizer(const Tokenizer&) = delete;
    Tokenizer& operator=(const Tokenizer&) = delete;

    // Encodes UTF-8 text into ModernVBERT token IDs wrapped with [cls_id, ..., sep_id].
    // Rejects invalid UTF-8 and prompts that exceed max_tokens.
    std::vector<std::int32_t> encode(std::string_view text, std::size_t max_tokens) const;

    std::int32_t vocab_size() const noexcept;
    std::int32_t cls_id() const noexcept;
    std::int32_t sep_id() const noexcept;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace trtmc::modernvbert
