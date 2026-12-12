/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string_view>
#include <unicode/regex.h>
#include <unordered_map>
#include <vector>

namespace trtmc::lilt {

class Tokenizer {
  public:
    Tokenizer(std::string_view source, int32_t vocab_size);
    std::vector<int32_t> encode_word(std::string_view word, size_t token_limit) const;

  private:
    struct Merge {
        size_t rank;
        int32_t token;
    };
    void encode_bytes(std::string_view bytes, size_t token_limit,
                      std::vector<int32_t>& output) const;
    void encode_text(std::string_view text, size_t token_limit, std::vector<int32_t>& output) const;
    std::array<int32_t, 256> byte_ids_;
    int32_t mask_token_id_;
    std::unordered_map<uint64_t, Merge> merges_;
    std::unique_ptr<icu::RegexPattern> regex_;
};

} // namespace trtmc::lilt
