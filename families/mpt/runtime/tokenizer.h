/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

// NFC and ByteLevel BPE for MPT.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace trtmc::mpt {

class Tokenizer {
  public:
    static std::unique_ptr<Tokenizer> create(std::string_view tokenizer_json);
    ~Tokenizer();
    Tokenizer(const Tokenizer&) = delete;
    Tokenizer& operator=(const Tokenizer&) = delete;

    // Reject token sequences beyond the request's remaining cache capacity.
    std::vector<std::int32_t> encode(std::string_view text, std::size_t max_tokens) const;
    // The largest id of a base vocabulary or added token.
    std::int32_t max_id() const;
    // Skips special tokens, as HF decode(skip_special_tokens=True).
    std::string decode(const std::vector<std::int32_t>& ids) const;

  private:
    struct State;
    explicit Tokenizer(std::unique_ptr<State> state);
    std::unique_ptr<State> state_;
};

} // namespace trtmc::mpt
