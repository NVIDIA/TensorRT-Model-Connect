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
#include <vector>

namespace trtmc::prophetnet {

class Tokenizer {
  public:
    Tokenizer(std::string_view data, std::int32_t vocab, std::int32_t pad);
    std::vector<std::int32_t> encode(std::string_view source, std::size_t capacity) const;
    std::string decode(const std::vector<std::int32_t>& ids) const;

  private:
    void append_word(std::string_view word, std::vector<std::int32_t>& ids) const;
    std::unordered_map<std::string, std::int32_t> ids_;
    std::vector<std::string> tokens_;
    std::vector<std::int32_t> specials_;
    std::int32_t unk_;
    std::int32_t sep_;
};

} // namespace trtmc::prophetnet
