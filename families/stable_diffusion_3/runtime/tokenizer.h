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

namespace trtmc {

namespace stable_diffusion_3 {
inline bool valid_token_id(std::int64_t id, std::size_t limit) {
    return id >= 0 && id <= std::numeric_limits<std::int32_t>::max() &&
           static_cast<std::uint64_t>(id) < limit;
}

inline bool valid_added_token(std::string_view content, std::int64_t id, std::size_t limit) {
    return !content.empty() && valid_token_id(id, limit);
}
} // namespace stable_diffusion_3

class ITokenizer {
  public:
    virtual ~ITokenizer() = default;
    virtual std::vector<std::int32_t> encode(const std::string& text) const = 0;
    virtual std::string decode(const std::vector<std::int32_t>& ids) const = 0;
    virtual std::int32_t id_for_token(std::string_view token) const = 0;
    virtual std::string token_for_id(std::int32_t id) const = 0;
};

std::unique_ptr<ITokenizer> CreateBpeTokenizer(const char* tokenizer_json_data,
                                               std::size_t tokenizer_json_size,
                                               bool add_special_tokens = false);
std::unique_ptr<ITokenizer> CreateUnigramTokenizer(const char* tokenizer_json_data,
                                                   std::size_t tokenizer_json_size,
                                                   bool add_special_tokens = true);

} // namespace trtmc
