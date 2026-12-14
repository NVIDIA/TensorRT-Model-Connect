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

namespace trtmc::tapas {

inline nlohmann::json parse_json(std::string_view source) {
    using Event = nlohmann::json::parse_event_t;
    if (source.find(char{0}) != std::string_view::npos)
        throw std::runtime_error("TAPAS JSON contains a raw NUL byte");
    std::vector<std::unordered_set<std::string>> keys;
    const auto check = [&keys](int depth, Event event, nlohmann::json& value) {
        if (depth > 8)
            throw std::runtime_error("TAPAS JSON is nested too deeply");
        if (event == Event::object_start) {
            keys.emplace_back();
        } else if (event == Event::object_end) {
            keys.pop_back();
        } else if (event == Event::key && !keys.back().insert(value.get<std::string>()).second) {
            throw std::runtime_error("TAPAS JSON contains a duplicate key");
        }
        return true;
    };
    return nlohmann::json::parse(source, check);
}

} // namespace trtmc::tapas
