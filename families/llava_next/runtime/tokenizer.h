/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "trtmc/runtime/span.h"

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace trtmc::llava_next {
class ITokenizer {
  public:
    virtual ~ITokenizer() = default;
    virtual std::vector<int32_t> encode(std::string_view text) const = 0;
    virtual std::string decode(const std::vector<int32_t>& ids) const = 0;
    virtual int32_t id_for_token(std::string_view token) const = 0;
    virtual std::size_t vocabulary_size() const = 0;
    virtual std::size_t longest_token() const = 0;
};

int32_t greedy_token(Span<const float> logits, std::size_t vocabulary_size);

std::unique_ptr<ITokenizer> make_tokenizer(std::string_view json);
} // namespace trtmc::llava_next
