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

namespace trtmc::jais2 {

class Tokenizer {
  public:
    Tokenizer(std::string_view json, std::int32_t vocabulary_limit);
    ~Tokenizer();
    std::int32_t vocab_size() const;
    std::int32_t bos_id() const;
    std::vector<std::int32_t> encode(std::string_view text, std::size_t budget) const;
    std::string decode(const std::vector<std::int32_t>& ids) const;

  private:
    struct State;
    std::unique_ptr<State> state_;
};

} // namespace trtmc::jais2
