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

namespace trtmc::tapas {

class ITokenizer {
  public:
    virtual ~ITokenizer() = default;
    virtual std::vector<std::int32_t> encode(const std::string& text) const = 0;
    virtual std::int32_t id_for_token(std::string_view token) const = 0;
};

std::unique_ptr<ITokenizer> CreateWordPieceTokenizer(std::string_view tokenizer_data,
                                                     std::size_t vocab_size,
                                                     std::string_view unicode_data);

} // namespace trtmc::tapas
