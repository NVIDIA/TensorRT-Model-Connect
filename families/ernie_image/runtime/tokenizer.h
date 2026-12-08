/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <array>
#include <cstdint>
#include <map>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

namespace trtmc::ernie_image {
class Tokenizer {
  public:
    explicit Tokenizer(const nlohmann::json& description);
    std::vector<std::int32_t> encode(const std::string& text) const;

  private:
    std::array<std::int32_t, 256> bytes_{};
    std::map<std::pair<std::int32_t, std::int32_t>, std::pair<int, std::int32_t>> merges_;
};
} // namespace trtmc::ernie_image
