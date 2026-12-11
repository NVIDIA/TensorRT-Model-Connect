/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace trtmc::ltx2 {

struct TextInput {
    std::vector<std::int32_t> ids;
    std::vector<std::int32_t> mask;
};

class Tokenizer {
  public:
    explicit Tokenizer(const std::string& json);
    TextInput encode(std::string_view text, std::size_t length) const;

  private:
    std::unordered_map<std::string, std::int32_t> vocab_;
    std::unordered_map<std::uint64_t, std::pair<std::size_t, std::int32_t>> merges_;
};

} // namespace trtmc::ltx2
