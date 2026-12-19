/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace trtmc::krea2 {

class Tokenizer {
  public:
    explicit Tokenizer(std::string_view document);
    ~Tokenizer();
    std::vector<std::int32_t>
    encode(std::string_view text,
           std::size_t limit = std::numeric_limits<std::size_t>::max()) const;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace trtmc::krea2
