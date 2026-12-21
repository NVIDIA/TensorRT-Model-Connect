/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace trtmc::voxtral_realtime {

// Bytes of every token id from the bundle's vocabulary.bin section.
class Vocabulary {
  public:
    Vocabulary(const std::vector<char>& table, std::int32_t num_special_tokens);
    std::int32_t size() const noexcept { return static_cast<std::int32_t>(offsets_.size()) - 1; }
    // The checkpoint tokenizer's decode with special tokens ignored: each run of
    // regular tokens is joined and decoded as UTF-8 (invalid bytes become
    // U+FFFD).
    std::string decode(const std::vector<std::int32_t>& ids) const;

  private:
    std::vector<std::uint32_t> offsets_;
    std::string bytes_;
    std::int32_t num_special_tokens_;
};

// UTF-8 decoding with U+FFFD for every maximal invalid subsequence.
std::string decode_utf8_replace(std::string_view bytes);

} // namespace trtmc::voxtral_realtime
