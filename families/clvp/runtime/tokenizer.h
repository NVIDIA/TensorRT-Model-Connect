/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace trtmc::clvp {
class Tokenizer {
  public:
    explicit Tokenizer(std::string_view json);
    std::vector<std::int32_t> encode(std::string_view text, std::size_t limit) const;

  private:
    void append_piece(std::string_view piece, std::vector<std::int32_t>& ids) const;
    std::unordered_map<std::string, std::int32_t> vocabulary_;
    std::unordered_map<std::string, std::size_t> ranks_;
};
} // namespace trtmc::clvp
