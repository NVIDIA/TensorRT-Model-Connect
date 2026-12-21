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

namespace trtmc::deepseek_vl {

class Tokenizer {
  public:
    explicit Tokenizer(std::string_view document);
    ~Tokenizer();
    Tokenizer(Tokenizer&&) noexcept;
    Tokenizer& operator=(Tokenizer&&) noexcept;

    std::vector<std::int32_t> prompt(std::string_view question, std::size_t token_budget) const;
    std::string decode(const std::vector<std::int32_t>& ids) const;

  private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace trtmc::deepseek_vl
