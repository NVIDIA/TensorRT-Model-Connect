/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "families/anima/runtime/t5_charsmap.h"

#include <cstdint>
#include <map>
#include <nlohmann/json.hpp>
#include <string>
#include <unordered_map>
#include <vector>
namespace trtmc::anima {
class T5Tokenizer {
  public:
    explicit T5Tokenizer(const nlohmann::json& description);
    std::vector<std::int32_t> encode(const std::string&) const;

  private:
    struct PieceNode {
        std::unordered_map<char, std::size_t> children;
        std::int32_t id{-1};
        float score{0.0F};
    };

    std::vector<std::int32_t> encode_piece(const std::string& piece) const;

    CharsMap chars_map_;
    std::vector<PieceNode> vocabulary_{{}};
    float unknown_score_{-10.0F};
    std::map<std::string, std::int32_t> added_;
};
} // namespace trtmc::anima
