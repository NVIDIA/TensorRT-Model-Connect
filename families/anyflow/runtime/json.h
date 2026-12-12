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

namespace trtmc::anyflow {

inline nlohmann::json parse_unique_json(std::string_view document) {
    if (document.find('\0') != std::string_view::npos)
        throw std::invalid_argument("AnyFlow JSON contains a NUL");
    std::vector<std::unordered_set<std::string>> keys;
    auto callback = [&](int, nlohmann::json::parse_event_t event, nlohmann::json& token) {
        using Event = nlohmann::json::parse_event_t;
        if (event == Event::object_start) {
            keys.emplace_back();
        } else if (event == Event::key) {
            const auto& key = token.get_ref<const std::string&>();
            if (!keys.back().insert(key).second)
                throw std::invalid_argument("Duplicate AnyFlow JSON key: " + key);
        } else if (event == Event::object_end) {
            keys.pop_back();
        }
        return true;
    };
    return nlohmann::json::parse(document.begin(), document.end(), callback);
}

} // namespace trtmc::anyflow
