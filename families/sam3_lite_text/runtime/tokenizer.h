/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <cstdint>
#include <map>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>
namespace trtmc::sam3_lite_text {
class Tokenizer {
  public:
    explicit Tokenizer(const nlohmann::json&);
    std::vector<std::int32_t> encode(const std::string&) const;

  private:
    std::map<std::string, std::int32_t> vocab_;
    std::map<std::pair<std::string, std::string>, int> ranks_;
};
} // namespace trtmc::sam3_lite_text
