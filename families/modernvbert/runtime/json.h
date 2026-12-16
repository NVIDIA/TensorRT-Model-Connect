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

namespace trtmc::modernvbert {

inline nlohmann::json parse_object(std::string_view serialized) {
    if (serialized.find('\0') != std::string_view::npos)
        throw std::invalid_argument("ModernVBERT JSON contains a raw NUL byte");
    std::vector<std::unordered_set<std::string>> keys;
    const auto unique = [&](int, nlohmann::json::parse_event_t event, nlohmann::json& node) {
        if (event == nlohmann::json::parse_event_t::object_start) {
            keys.emplace_back();
        } else if (event == nlohmann::json::parse_event_t::object_end) {
            keys.pop_back();
        } else if (event == nlohmann::json::parse_event_t::key &&
                   !keys.back().insert(node.get<std::string>()).second) {
            throw std::invalid_argument("ModernVBERT JSON contains a duplicate key");
        }
        return true;
    };
    auto result = nlohmann::json::parse(serialized, unique);
    if (!result.is_object())
        throw std::invalid_argument("ModernVBERT metadata must be a JSON object");
    return result;
}

} // namespace trtmc::modernvbert
