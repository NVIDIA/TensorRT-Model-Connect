/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace trtmc::skyreels_v2 {

class Tokenizer {
  public:
    explicit Tokenizer(std::string_view json);
    std::vector<int32_t> encode(std::string_view prompt) const;

  private:
    struct Node {
        std::unordered_map<unsigned char, std::size_t> edges;
        int32_t id{-1};
        double score{0};
    };
    void insert(std::string_view text, int32_t id, double score);
    void encode_piece(std::string_view piece, std::vector<int32_t>& ids) const;
    std::vector<Node> suffixes_{1};
    std::vector<Node> added_{1};
    double unknown_score_{0};
};

} // namespace trtmc::skyreels_v2
