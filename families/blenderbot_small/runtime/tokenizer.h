/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace trtmc::blenderbot_small {

class Tokenizer {
  public:
    Tokenizer(std::string_view data, std::int32_t vocab_size);
    std::vector<std::int32_t> encode(std::string_view text, std::size_t capacity) const;
    std::string decode(const std::vector<std::int32_t>& ids) const;

  private:
    void append_plain(std::string_view text, std::vector<std::int32_t>& ids,
                      std::size_t capacity) const;
    void append_word(std::string_view word, std::vector<std::int32_t>& ids,
                     std::size_t capacity) const;

    std::unordered_map<std::string, std::int32_t> vocab_;
    std::unordered_map<std::string, std::size_t> ranks_;
    std::unordered_map<std::string, std::int32_t> specials_;
    std::unordered_set<std::int32_t> special_ids_;
    std::vector<std::string> tokens_;
    std::int32_t unk_id_;
    std::size_t max_symbol_bytes_ = 4;
};

} // namespace trtmc::blenderbot_small
