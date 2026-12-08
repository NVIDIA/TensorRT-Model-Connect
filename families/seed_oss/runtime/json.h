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

namespace trtmc::seed_oss {

inline nlohmann::json parse_no_duplicates(std::string_view serialized) {
    std::vector<std::unordered_set<std::string>> keys;
    return nlohmann::json::parse(
        serialized, [&](int, nlohmann::json::parse_event_t event, nlohmann::json& parsed) {
            if (event == nlohmann::json::parse_event_t::object_start)
                keys.emplace_back();
            if (event == nlohmann::json::parse_event_t::object_end)
                keys.pop_back();
            if (event == nlohmann::json::parse_event_t::key &&
                !keys.back().insert(parsed.get<std::string>()).second)
                throw std::invalid_argument("Repeated Seed-OSS JSON key");
            return true;
        });
}

} // namespace trtmc::seed_oss
