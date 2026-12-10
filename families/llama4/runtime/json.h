/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace trtmc::llama4 {

inline nlohmann::json parse_no_duplicates(std::string_view serialized) {
    if (serialized.find('\0') != std::string_view::npos)
        throw std::invalid_argument("Llama 4 JSON input must not contain NUL bytes");
    std::vector<std::unordered_set<std::string>> keys;
    return nlohmann::json::parse(
        serialized.begin(), serialized.end(),
        [&](int, nlohmann::json::parse_event_t event, nlohmann::json& parsed) {
            if (event == nlohmann::json::parse_event_t::object_start)
                keys.emplace_back();
            if (event == nlohmann::json::parse_event_t::object_end)
                keys.pop_back();
            if (event == nlohmann::json::parse_event_t::key &&
                !keys.back().insert(parsed.get<std::string>()).second)
                throw std::invalid_argument("Repeated Llama 4 JSON key");
            return true;
        });
}

} // namespace trtmc::llama4
