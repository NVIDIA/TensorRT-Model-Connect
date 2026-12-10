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

namespace trtmc::nougat {

inline nlohmann::json parse_bundle_json(const std::vector<char>& data) {
    if (std::find(data.begin(), data.end(), '\0') != data.end())
        throw std::runtime_error("nougat bundle JSON contains an embedded NUL");
    using Json = nlohmann::json;
    std::vector<std::unordered_set<std::string>> objects;
    return Json::parse(data.begin(), data.end(), [&](int, Json::parse_event_t event, Json& value) {
        switch (event) {
        case Json::parse_event_t::object_start:
            objects.emplace_back();
            break;
        case Json::parse_event_t::object_end:
            objects.pop_back();
            break;
        case Json::parse_event_t::key:
            if (!objects.back().insert(value.get<std::string>()).second)
                throw std::runtime_error("nougat bundle JSON contains a duplicate key");
            break;
        default:
            break;
        }
        return true;
    });
}

} // namespace trtmc::nougat
