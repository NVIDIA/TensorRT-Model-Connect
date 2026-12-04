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
    // Throws std::invalid_argument if the input exceeds the raw byte limit or token budget.
    std::vector<int32_t> encode(std::string_view text,
                                size_t budget = std::numeric_limits<size_t>::max()) const;
    // Skips special tokens and ids without a token, as the reference does; byte-level BPE output
    // is not space-normalized.
    std::string decode(const std::vector<int32_t>& ids) const;
    // Limit raw bytes before normalization and splitting. This allows extra bytes
    // for NFC contractions and bounds work even for bytes absent from the vocabulary.
    size_t max_bytes(size_t budget) const;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace trtmc::exaone4_5
