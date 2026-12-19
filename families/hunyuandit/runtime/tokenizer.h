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

namespace trtmc::hunyuandit {

struct TokenizedPrompt {
    std::vector<std::int32_t> ids;
    std::vector<std::int32_t> mask;
    std::size_t valid{0};
};
inline constexpr std::size_t kBertTokenCount = 77;
inline constexpr std::size_t kT5TokenCount = 256;
inline constexpr std::size_t kMaxPromptBytes = 65536;

class ITokenizer {
  public:
    virtual ~ITokenizer() = default;
    virtual TokenizedPrompt encode_padded(const std::string& text) const = 0;
};

std::unique_ptr<ITokenizer> CreateWordPieceTokenizer(const char* data, std::size_t len);

} // namespace trtmc::hunyuandit
