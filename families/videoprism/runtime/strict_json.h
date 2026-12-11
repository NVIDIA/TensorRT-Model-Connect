/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <algorithm>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace trtmc::videoprism {

template <typename Iterator>
nlohmann::json parse_json(Iterator begin, Iterator end) {
    if (std::find(begin, end, '\0') != end)
        throw std::invalid_argument("raw NUL byte in VideoPrism bundle JSON");
    using Json = nlohmann::json;
    using Event = Json::parse_event_t;
    std::vector<std::unordered_set<std::string>> keys;
    const auto check_key = [&](int, Event event, Json& value) {
        switch (event) {
        case Event::object_start:
            keys.emplace_back();
            break;
        case Event::key:
            if (!keys.back().insert(value.get_ref<const std::string&>()).second)
                throw std::invalid_argument("duplicate key in VideoPrism bundle JSON");
            break;
        case Event::object_end:
            keys.pop_back();
            break;
        default:
            break;
        }
        return true;
    };
    return Json::parse(begin, end, check_key);
}

} // namespace trtmc::videoprism
