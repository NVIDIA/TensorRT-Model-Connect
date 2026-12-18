/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "trtmc/internal/config.h"

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace trtmc {

class ITokenizer {
  public:
    virtual ~ITokenizer() = default;
    // Zero means this tokenizer can drop or normalize arbitrary source bytes.
    virtual std::size_t max_input_bytes_per_token() const noexcept { return 0; }
    void validate_input_size(std::size_t bytes, std::size_t capacity) const {
        if (bytes > 256 * 1024)
            throw internal::ConfigError("Llama retained text exceeds 256 KiB");
        const auto width = max_input_bytes_per_token();
        if (width && bytes && (bytes - 1) / width >= capacity)
            throw internal::ConfigError("Llama text prefix exceeds bundle capacity");
    }
    virtual std::vector<std::int32_t> encode(const std::string& text) const = 0;
    virtual std::string decode(const std::vector<std::int32_t>& ids) const = 0;
    virtual std::int32_t id_for_token(std::string_view token) const = 0;
    virtual std::string token_for_id(std::int32_t id) const = 0;
};

std::unique_ptr<ITokenizer> CreateBpeTokenizer(const char* tokenizer_json_data,
                                               std::size_t tokenizer_json_size,
                                               bool add_special_tokens = false);

} // namespace trtmc
