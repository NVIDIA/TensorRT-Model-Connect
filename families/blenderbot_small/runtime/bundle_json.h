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

namespace trtmc::blenderbot_small {

inline nlohmann::json parse_bundle_json(std::string_view text) {
    if (text.find('\0') != std::string_view::npos)
        throw std::invalid_argument("Raw NUL in BlenderBot Small bundle JSON");
    using Json = nlohmann::json;
    using Event = Json::parse_event_t;
    std::vector<std::unordered_set<std::string>> objects;
    const auto check = [&](int depth, Event event, Json& value) {
        if (depth > 32)
            throw std::invalid_argument("BlenderBot Small bundle JSON is nested too deeply");
        if (event == Event::object_start)
            objects.emplace_back();
        else if (event == Event::object_end)
            objects.pop_back();
        else if (event == Event::key && !objects.back().insert(value.get<std::string>()).second)
            throw std::invalid_argument("Duplicate BlenderBot Small bundle JSON key");
        return true;
    };
    return Json::parse(text, check);
}

} // namespace trtmc::blenderbot_small
