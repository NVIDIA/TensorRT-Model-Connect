/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace trtmc::qwen4_moe_fp8 {
class Tokenizer {
  public:
    explicit Tokenizer(std::string_view serialized);
    ~Tokenizer();
    std::vector<int32_t> encode(std::string_view text, std::size_t max_tokens,
                                bool recognize_special = true) const;
    std::string decode(const std::vector<int32_t>& ids) const;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace trtmc::qwen4_moe_fp8
