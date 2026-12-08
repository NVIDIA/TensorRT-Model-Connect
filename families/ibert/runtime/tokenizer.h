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

namespace trtmc::ibert {

class ByteLevelBpeTokenizer {
  public:
    ByteLevelBpeTokenizer(std::string_view tokenizer_json, std::int32_t expected_vocab_size,
                          std::int32_t expected_bos_id, std::int32_t expected_eos_id,
                          std::int32_t expected_mask_id);
    ~ByteLevelBpeTokenizer();

    ByteLevelBpeTokenizer(const ByteLevelBpeTokenizer&) = delete;
    ByteLevelBpeTokenizer& operator=(const ByteLevelBpeTokenizer&) = delete;
    ByteLevelBpeTokenizer(ByteLevelBpeTokenizer&&) noexcept;
    ByteLevelBpeTokenizer& operator=(ByteLevelBpeTokenizer&&) noexcept;

    // Encode UTF-8 text into unframed body token IDs. Stops as soon as more than
    // max_body_tokens have been produced so callers can reject oversized inputs cleanly.
    std::vector<std::int32_t> encode_body(std::string_view text, std::size_t max_body_tokens) const;

    std::int32_t bos_token_id() const noexcept;
    std::int32_t eos_token_id() const noexcept;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace trtmc::ibert
