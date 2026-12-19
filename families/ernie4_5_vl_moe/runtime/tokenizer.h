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

namespace trtmc::ernie4_5_vl_moe {

class Tokenizer {
  public:
    explicit Tokenizer(std::string_view json);
    std::size_t vocabulary_size() const noexcept { return pieces_.size(); }
    std::vector<int32_t> encode(std::string_view text) const;
    std::string decode(const std::vector<int32_t>& tokens) const;

  private:
    enum class Kind : int {
        Normal = 1,
        Unknown = 2,
        Control = 3,
        UserDefined = 4,
        Byte = 6,
        Added = 7
    };
    struct Piece {
        std::string bytes;
        float score;
        Kind kind;
    };
    std::vector<Piece> pieces_;
    std::unordered_map<std::string, int32_t> ids_;
    std::array<std::vector<int32_t>, 256> specials_;
    std::array<int32_t, 256> byte_ids_{};
};

} // namespace trtmc::ernie4_5_vl_moe
