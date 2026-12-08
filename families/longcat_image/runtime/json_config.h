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

namespace trtmc::longcat_image {

inline nlohmann::json parse_unique_json(std::string_view text) {
    if (text.find('\0') != std::string_view::npos)
        throw std::runtime_error("Raw NUL byte in bundle JSON");
    using Event = nlohmann::json::parse_event_t;
    std::vector<std::unordered_set<std::string>> keys;
    const auto check = [&keys](int, Event event, nlohmann::json& value) {
        if (event == Event::object_start) {
            keys.emplace_back();
        } else if (event == Event::object_end) {
            keys.pop_back();
        } else if (event == Event::key && !keys.back().insert(value.get<std::string>()).second) {
            throw std::runtime_error("Duplicate JSON field " + value.get<std::string>());
        }
        return true;
    };
    return nlohmann::json::parse(text, check);
}

} // namespace trtmc::longcat_image
