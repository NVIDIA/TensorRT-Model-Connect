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

namespace trtmc::deepseek_vl_hybrid {

inline nlohmann::json parse_unique_json(std::string_view document) {
    if (document.find('\0') != std::string_view::npos)
        throw std::runtime_error("DeepSeek-VL Hybrid JSON contains a raw NUL");
    using Json = nlohmann::json;
    std::vector<std::unordered_set<std::string>> keys;
    return Json::parse(
        document.begin(), document.end(), [&](int, Json::parse_event_t event, Json& value) {
            if (event == Json::parse_event_t::object_start)
                keys.emplace_back();
            else if (event == Json::parse_event_t::object_end)
                keys.pop_back();
            else if (event == Json::parse_event_t::key &&
                     !keys.back().insert(value.get_ref<const std::string&>()).second)
                throw std::runtime_error("DeepSeek-VL Hybrid JSON repeats an object key");
            return true;
        });
}

} // namespace trtmc::deepseek_vl_hybrid
