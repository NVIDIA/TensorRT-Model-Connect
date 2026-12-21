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

namespace trtmc::deepseek_vl_hybrid {

inline constexpr std::int32_t kBosToken = 100000;
inline constexpr std::int32_t kEosToken = 100001;
inline constexpr std::int32_t kImageTokenId = 100015;
inline constexpr std::int32_t kVocabularySize = 102400;

class Tokenizer {
  public:
    explicit Tokenizer(std::string_view document);
    std::vector<std::int32_t> encode(std::string_view text, std::size_t limit) const;
    std::string decode(const std::vector<std::int32_t>& ids) const;

  private:
    struct Rule {
        std::size_t rank;
        std::int32_t token;
    };
    static std::uint64_t pair(std::int32_t left, std::int32_t right);
    void encode_plain(std::string_view text, std::vector<std::int32_t>& ids,
                      std::size_t limit) const;
    void merge(std::string_view bytes, std::vector<std::int32_t>& ids, std::size_t limit) const;

    std::vector<std::string> bytes_;
    std::array<std::int32_t, 256> single_{};
    std::vector<std::string> added_;
    std::vector<std::string> added_bytes_;
    std::unordered_map<std::uint64_t, Rule> rules_;
};

std::string_view rstrip_unicode(std::string_view text);

} // namespace trtmc::deepseek_vl_hybrid
