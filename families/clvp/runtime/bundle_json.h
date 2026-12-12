/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cmath>
#include <cstdint>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace trtmc::clvp {
inline nlohmann::json parse_bundle_json(std::string_view bytes) {
    if (bytes.find('\0') != std::string_view::npos)
        throw std::invalid_argument("CLVP JSON contains a null byte");
    std::vector<std::unordered_set<std::string>> keys;
    return nlohmann::json::parse(
        bytes, [&](int depth, nlohmann::json::parse_event_t event, const nlohmann::json& value) {
            using Event = nlohmann::json::parse_event_t;
            if (depth > 16)
                throw std::invalid_argument("CLVP JSON nesting exceeds its supported depth");
            if (event == Event::object_start)
                keys.emplace_back();
            else if (event == Event::key && !keys.back().insert(value.get<std::string>()).second)
                throw std::invalid_argument("CLVP JSON contains a duplicate key");
            else if (event == Event::object_end)
                keys.pop_back();
            return true;
        });
}

inline std::uint32_t bundle_integer(const nlohmann::json& value, std::uint32_t maximum) {
    if (value.is_number_integer() && !value.is_number_unsigned() && value.get<std::int64_t>() == 0)
        return 0;
    if (!value.is_number_unsigned() || value.get<std::uint64_t>() > maximum)
        throw std::invalid_argument("CLVP JSON requires a bounded unsigned integer");
    return value.get<std::uint32_t>();
}

inline double bundle_alpha(const nlohmann::json& value) {
    if (!value.is_number())
        throw std::invalid_argument("CLVP DDIM alpha must be numeric");
    const double alpha = value.get<double>();
    if (!std::isfinite(alpha) || alpha <= 0 || alpha > 1)
        throw std::invalid_argument("CLVP DDIM alpha is out of range");
    return alpha;
}
} // namespace trtmc::clvp
