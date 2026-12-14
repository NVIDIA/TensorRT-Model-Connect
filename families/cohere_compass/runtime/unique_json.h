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

namespace trtmc::cohere_compass {

inline nlohmann::json parse_unique_json(std::string_view serialized) {
    if (serialized.find('\0') != std::string_view::npos)
        throw std::invalid_argument("raw NUL in Cohere Compass JSON");
    using Json = nlohmann::json;
    using Event = Json::parse_event_t;
    std::vector<std::unordered_set<std::string>> keys;
    return Json::parse(serialized, [&keys](int, Event event, Json& value) {
        if (event == Event::object_start)
            keys.emplace_back();
        else if (event == Event::object_end)
            keys.pop_back();
        else if (event == Event::key && !keys.back().insert(value.get<std::string>()).second)
            throw std::invalid_argument("duplicate Cohere Compass JSON key");
        return true;
    });
}

} // namespace trtmc::cohere_compass
