/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <unicode/regex.h>
#include <unordered_map>
#include <vector>

namespace trtmc::xlstm {

class Tokenizer {
  public:
    explicit Tokenizer(std::string_view json, std::int32_t vocab_size);
    std::vector<std::int32_t> encode(std::string_view text) const;
    std::string decode(const std::vector<std::int32_t>& ids) const;

  private:
    struct Merge {
        std::size_t rank;
        std::int32_t id;
    };
    struct Added {
        std::string text;
        std::int32_t id;
    };
    void encode_segment(std::string_view bytes, bool raw, std::vector<std::int32_t>& result) const;
    void encode_plain(std::string_view bytes, std::vector<std::int32_t>& result) const;
    void encode_piece(std::string_view bytes, std::vector<std::int32_t>& result) const;

    std::array<std::int32_t, 256> byte_to_id_{};
    std::unordered_map<std::uint64_t, Merge> merges_;
    std::vector<std::string> decoded_;
    std::vector<bool> defined_;
    std::vector<Added> raw_added_;
    std::vector<Added> normalized_added_;
    std::unique_ptr<icu::RegexPattern> pattern_;
};

} // namespace trtmc::xlstm
