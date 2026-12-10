/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "trtmc/runtime/span.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace trtmc::reformer {

// Character/byte-level codec matching google/reformer-enwik8:
// each UTF-8 byte b in [0, 255] encodes to token ID (b + 2), with 0=pad and 1=reserved.
// Decoding skips IDs <= 1 and configured EOS IDs, and replaces ill-formed UTF-8 byte
// subsequences with U+FFFD following the Unicode maximal-subpart rule.
class ByteCodec {
  public:
    ByteCodec(std::int32_t vocab_size, std::vector<std::int32_t> eos_token_ids);

    std::int32_t vocab_size() const noexcept { return vocab_size_; }

    std::vector<std::int32_t> encode(std::string_view text, std::size_t max_tokens) const;
    std::string decode(Span<const std::int32_t> ids) const;

  private:
    bool is_eos(std::int32_t id) const noexcept;

    std::int32_t vocab_size_;
    std::vector<std::int32_t> eos_token_ids_;
};

} // namespace trtmc::reformer
