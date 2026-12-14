/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace trtmc::flex_olmo {

class Tokenizer {
  public:
    Tokenizer(std::string_view document, std::int32_t vocab_size);
    ~Tokenizer();

    std::vector<std::int32_t> encode(const std::string& text) const;
    std::string decode(const std::vector<std::int32_t>& ids) const;
    bool contains(std::int32_t id) const;

  private:
    struct Data;
    std::unique_ptr<const Data> data_;
};

} // namespace trtmc::flex_olmo
