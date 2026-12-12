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

namespace trtmc::longt5 {

class Tokenizer {
  public:
    explicit Tokenizer(std::string_view json);
    ~Tokenizer();
    std::vector<std::int32_t> encode(std::string_view text, std::size_t limit) const;
    std::string decode(const std::vector<std::int32_t>& ids) const;

  private:
    struct Data;
    std::unique_ptr<Data> data_;
};

} // namespace trtmc::longt5
