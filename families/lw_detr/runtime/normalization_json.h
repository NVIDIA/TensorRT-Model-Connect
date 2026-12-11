/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace trtmc::lw_detr {

inline nlohmann::json parse_unique_json(const std::vector<char>& data) {
    if (std::find(data.begin(), data.end(), '\0') != data.end())
        throw std::invalid_argument("LW-DETR runtime.json contains a raw NUL byte");
    using Event = nlohmann::json::parse_event_t;
    std::vector<std::unordered_set<std::string>> keys;
    auto parsed = nlohmann::json::parse(
        data.begin(), data.end(), [&keys](int, Event event, nlohmann::json& value) {
            if (event == Event::object_start)
                keys.emplace_back();
            else if (event == Event::object_end)
                keys.pop_back();
            else if (event == Event::key && !keys.back().insert(value.get<std::string>()).second)
                throw std::invalid_argument("LW-DETR runtime.json contains a duplicate key");
            return true;
        });
    if (!parsed.is_object())
        throw std::invalid_argument("LW-DETR runtime.json must be a JSON object");
    return parsed;
}

inline std::vector<float> normalization_channels(const nlohmann::json& values) {
    if (!values.is_array() || values.size() != 3)
        throw std::invalid_argument("LW-DETR normalization requires three numeric channels");

    std::vector<float> result;
    result.reserve(3);
    constexpr auto limit = static_cast<double>(std::numeric_limits<float>::max());
    for (const auto& value : values) {
        if (!value.is_number())
            throw std::invalid_argument("LW-DETR normalization channel must be numeric");
        const double channel = value.get<double>();
        if (!std::isfinite(channel) || channel < -limit || channel > limit)
            throw std::invalid_argument("LW-DETR normalization channel exceeds float32 range");
        result.push_back(static_cast<float>(channel));
    }
    return result;
}

} // namespace trtmc::lw_detr
