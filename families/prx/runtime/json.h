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

namespace trtmc::prx {

inline nlohmann::json parse_unique_json(std::string_view text) {
    using Json = nlohmann::json;
    using Event = Json::parse_event_t;
    if (text.find('\0') != std::string_view::npos)
        throw std::invalid_argument("PRX JSON section contains a NUL");
    std::vector<std::unordered_set<std::string>> active_objects;
    return Json::parse(text.begin(), text.end(), [&](int, Event event, const Json& parsed) {
        switch (event) {
        case Event::object_start:
            active_objects.emplace_back();
            break;
        case Event::key:
            if (!active_objects.back().insert(parsed.get<std::string>()).second)
                throw std::invalid_argument("PRX JSON section contains a duplicate key");
            break;
        case Event::object_end:
            active_objects.pop_back();
            break;
        default:
            break;
        }
        return true;
    });
}

} // namespace trtmc::prx
