/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string_view>
#include <vector>

namespace trtmc::nystromformer {

class Tokenizer {
  public:
    virtual ~Tokenizer() = default;
    virtual std::vector<std::int32_t> encode(std::string_view text,
                                             std::size_t max_tokens) const = 0;
    virtual int vocabulary_size() const = 0;
    virtual int mask_id() const = 0;
};

std::unique_ptr<Tokenizer> make_tokenizer(std::string_view serialized);

} // namespace trtmc::nystromformer
