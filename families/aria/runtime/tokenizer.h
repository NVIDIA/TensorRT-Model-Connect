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

namespace trtmc::aria {

class ITokenizer {
  public:
    virtual ~ITokenizer() = default;
    virtual std::vector<int32_t> encode(std::string_view text,
                                        std::size_t max_tokens = 0) const = 0;
    virtual std::string decode(const std::vector<int32_t>& ids,
                               bool skip_special_tokens = true) const = 0;
    virtual int32_t id_for_token(std::string_view token) const = 0;
    virtual bool is_special_id(int32_t id) const = 0;
    virtual std::size_t vocab_size() const = 0;
    virtual std::size_t total_vocab_size() const = 0;
    virtual std::size_t max_token_bytes() const = 0;
};

std::unique_ptr<ITokenizer> CreateTokenizer(const char* json_data, std::size_t json_size);

} // namespace trtmc::aria
