/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace trtmc::udop {

class Tokenizer {
  public:
    explicit Tokenizer(std::string_view serialized);
    std::vector<std::int32_t> encode(std::string_view text) const;
    std::string decode(const std::vector<std::int32_t>& ids) const;

  private:
    struct Edge {
        std::unordered_map<unsigned char, std::size_t> children;
        std::int32_t token{-1};
    };

    void add_piece(std::string_view token, std::int32_t id);
    void encode_piece(std::string_view piece, std::vector<std::int32_t>& ids) const;

    std::vector<Edge> trie_{1};
    std::vector<std::string> vocabulary_;
    std::vector<double> scores_;
    std::vector<bool> special_;
    double unknown_score_{};
    std::int32_t unknown_id_{};
};

} // namespace trtmc::udop
