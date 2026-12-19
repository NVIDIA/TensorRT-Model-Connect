/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <nlohmann/json.hpp>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace trtmc::helios {

using Json = nlohmann::json;

inline Json decode_config(const std::vector<char>& raw) {
    if (std::find(raw.begin(), raw.end(), '\0') != raw.end())
        throw std::runtime_error("NUL byte in Helios bundle metadata");
    std::vector<std::set<std::string>> object_keys;
    return Json::parse(raw.begin(), raw.end(), [&](int, Json::parse_event_t event, Json& data) {
        if (event == Json::parse_event_t::object_start)
            object_keys.emplace_back();
        if (event == Json::parse_event_t::key &&
            !object_keys.back().insert(data.get<std::string>()).second)
            throw std::runtime_error("Duplicate key in Helios bundle metadata");
        if (event == Json::parse_event_t::object_end)
            object_keys.pop_back();
        return true;
    });
}

inline int checked_integer(const Json& config, const char* key, int minimum, int maximum) {
    const auto& value = config.at(key);
    if (!value.is_number_integer() || value < minimum || value > maximum)
        throw std::runtime_error(std::string("Invalid Helios bundle field ") + key);
    return value.get<int>();
}

inline float checked_float(const Json& value) {
    if (!value.is_number())
        throw std::runtime_error("Expected a number in Helios bundle metadata");
    const double parsed = value.get<double>();
    if (!std::isfinite(parsed) || std::abs(parsed) > std::numeric_limits<float>::max())
        throw std::runtime_error("Helios bundle number is outside the FP32 range");
    return static_cast<float>(parsed);
}

} // namespace trtmc::helios
