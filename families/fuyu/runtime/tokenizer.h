/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace trtmc::fuyu {

class Tokenizer {
  public:
    Tokenizer(std::string_view asset, int vocab_size, int eos);
    std::vector<int32_t> encode(std::string_view text, size_t budget) const;
    std::string decode(const std::vector<int32_t>& ids) const;

  private:
    struct Node {
        std::vector<std::pair<unsigned char, int>> children;
        int id{-1};
    };

    std::vector<Node> trie_{1};
    std::vector<std::string> pieces_;
    std::vector<double> scores_;
    std::vector<int> byte_values_;
    std::array<int, 256> byte_ids_{};
    double unknown_score_{};
    size_t longest_piece_{};
    int eos_{};

    void encode_normalized(std::string_view text, size_t budget, std::vector<int32_t>& out) const;
};

} // namespace trtmc::fuyu
