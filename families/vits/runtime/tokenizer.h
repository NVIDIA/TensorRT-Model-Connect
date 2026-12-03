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

namespace trtmc::vits {
class Tokenizer {
  public:
    Tokenizer(std::unordered_map<std::string, std::int32_t> vocab, std::int32_t capacity);
    std::vector<std::int32_t> encode(std::string_view text) const;

  private:
    std::unordered_map<std::string, std::int32_t> vocab_;
    std::int32_t capacity_;
};
} // namespace trtmc::vits
