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

namespace trtmc {

class ITokenizer {
  public:
    virtual ~ITokenizer() = default;
    // Zero means the tokenizer may discard source bytes during normalization.
    virtual std::size_t max_input_bytes_per_token() const noexcept = 0;
    virtual std::vector<std::int32_t> encode(const std::string& text,
                                             std::size_t max_tokens) const = 0;
    virtual std::string decode(const std::vector<std::int32_t>& ids) const = 0;
    virtual std::int32_t id_for_token(std::string_view token) const = 0;
    virtual std::string token_for_id(std::int32_t id) const = 0;
};

std::unique_ptr<ITokenizer> CreateBpeTokenizer(const char* tokenizer_json_data,
                                               std::size_t tokenizer_json_size,
                                               bool add_special_tokens = false);

} // namespace trtmc
