/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace trtmc::exaone4_5 {
// Byte-level BPE over a sequence of isolating regex splits, as serialized in tokenizer.json.
class Tokenizer {
  public:
    explicit Tokenizer(std::string_view serialized);
    ~Tokenizer();
    // Added tokens in the text are matched first (leftmost, then longest), like the reference.
    // Throws std::invalid_argument once the text needs more than `budget` tokens; a text whose
    // length alone needs more fails before it is tokenized.
    std::vector<int32_t> encode(std::string_view text,
                                size_t budget = std::numeric_limits<size_t>::max()) const;
    // Skips special tokens and ids without a token, as the reference does; byte-level BPE output
    // is not space-normalized.
    std::string decode(const std::vector<int32_t>& ids) const;
    // The most bytes a text needing at most `budget` tokens may hold: a token spans at most the
    // longest vocabulary entry or added token. A longer text is refused even when the vocabulary
    // would drop some of its bytes (carriage returns, for example).
    size_t max_bytes(size_t budget) const;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace trtmc::exaone4_5
