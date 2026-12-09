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

namespace trtmc::fsmt {

class Tokenizer {
  public:
    Tokenizer(std::string_view bundle, std::size_t vocab);
    ~Tokenizer();
    std::vector<std::int32_t> encode(std::string_view text, std::size_t capacity) const;
    std::string decode(const std::vector<std::int32_t>& tokens) const;

  private:
    struct Impl;
    std::unique_ptr<const Impl> impl_;
};

} // namespace trtmc::fsmt
