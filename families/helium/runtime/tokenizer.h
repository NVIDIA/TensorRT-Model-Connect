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

namespace trtmc::helium {

class Tokenizer {
  public:
    Tokenizer(std::string_view serialized, std::int32_t expected_vocab);
    Tokenizer(const Tokenizer&) = delete;
    Tokenizer& operator=(const Tokenizer&) = delete;

    std::vector<std::int32_t> encode(std::string_view text, std::size_t budget) const;
    std::string decode(const std::vector<std::int32_t>& ids) const;
    std::int32_t vocab_size() const { return static_cast<std::int32_t>(pieces_.size()); }
    std::int32_t bos_id() const { return 1; }

  private:
    struct Piece {
        std::string text;
        double score;
        bool special = false;
        int byte = -1;
    };
    struct Added {
        std::int32_t id;
        bool single_word;
    };
    void encode_segment(std::string_view text, std::vector<std::int32_t>& ids,
                        std::size_t budget) const;

    std::vector<Piece> pieces_;
    std::unordered_map<std::string_view, std::int32_t> vocab_;
    std::vector<Added> added_;
    std::array<std::int32_t, 256> bytes_{};
    std::size_t max_piece_bytes_ = 0;
    double unknown_score_ = 0;
};

} // namespace trtmc::helium
