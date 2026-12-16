/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace trtmc::idefics2 {
class Tokenizer {
  public:
    explicit Tokenizer(std::string_view model);
    static constexpr std::size_t kMaximumPromptBytes =
        (static_cast<std::size_t>(INT32_MAX) - 2048) / 3;
    Tokenizer(const Tokenizer&) = delete;
    Tokenizer& operator=(const Tokenizer&) = delete;
    Tokenizer(Tokenizer&&) = default;
    Tokenizer& operator=(Tokenizer&&) = default;

    std::vector<std::int32_t> encode_prompt(const std::string&) const;
    void validate_prompt_size(std::size_t bytes, std::uint32_t capacity) const;
    std::string decode(const std::vector<std::int32_t>&) const;

  private:
    struct Piece {
        std::string text;
        float score{0.0F};
        std::int32_t byte{-1};
    };

    void encode_ordinary(std::string_view text, std::vector<std::int32_t>& ids) const;

    std::vector<Piece> pieces_;
    std::unordered_map<std::string_view, std::int32_t> normal_ids_;
    std::array<std::int32_t, 256> byte_ids_;
    std::size_t max_source_bytes_per_token_{1};
};
} // namespace trtmc::idefics2
