/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <array>
#include <cstdint>
#include <map>
#include <nlohmann/json_fwd.hpp>
#include <string>
#include <string_view>
#include <vector>

namespace trtmc::hunyuan_image {

inline constexpr std::string_view kPromptPrefix =
    "<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, "
    "quantity, text, spatial relationships of the objects and background:<|im_end|>\n"
    "<|im_start|>user\n";
inline constexpr std::string_view kPromptSuffix = "<|im_end|>";
inline constexpr std::int64_t kPrefixTokens = 34;
inline constexpr std::int64_t kGlyphTokens = 128;

struct TokenBatch {
    std::vector<std::int32_t> ids;
    std::vector<float> mask;
};

struct AddedToken {
    std::string text;
    std::int32_t id;
    bool lstrip;
    bool rstrip;
};

class Tokenizer {
  public:
    explicit Tokenizer(const nlohmann::json& description, int text_vocab, int glyph_vocab);
    TokenBatch text(std::string_view prompt, std::size_t tokens) const;
    TokenBatch glyph(std::string_view prompt) const;

  private:
    std::vector<std::int32_t> bpe(std::string_view ordinary) const;
    std::array<std::int32_t, 256> bytes_{};
    std::map<std::pair<std::int32_t, std::int32_t>, std::pair<int, std::int32_t>> merges_;
    std::vector<AddedToken> text_special_;
    std::vector<AddedToken> glyph_special_;
    std::int32_t text_pad_;
};

std::string glyph_text(std::string_view prompt);

} // namespace trtmc::hunyuan_image
