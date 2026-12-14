/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstdint>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace trtmc::nllb_moe {

inline nlohmann::json parse_metadata(std::string_view raw) {
    if (raw.find('\0') != std::string_view::npos)
        throw std::invalid_argument("NLLB-MoE runtime metadata contains a NUL byte");
    using Event = nlohmann::json::parse_event_t;
    std::vector<std::unordered_set<std::string>> keys;
    const auto unique = [&keys](int, Event event, nlohmann::json& value) {
        switch (event) {
        case Event::object_start:
            keys.emplace_back();
            break;
        case Event::key:
            if (!keys.back().insert(value.get<std::string>()).second)
                throw std::invalid_argument("NLLB-MoE runtime metadata contains a duplicate key");
            break;
        case Event::object_end:
            keys.pop_back();
            break;
        default:
            break;
        }
        return true;
    };
    return nlohmann::json::parse(raw, unique);
}

inline int32_t checked_dimension(const nlohmann::json& config, const char* name) {
    const auto& value = config.at(name);
    constexpr auto maximum = std::numeric_limits<int32_t>::max();
    if (value.is_number_unsigned() && value.get<uint64_t>() <= static_cast<uint64_t>(maximum))
        return value.get<int32_t>();
    if (value.type() == nlohmann::json::value_t::number_integer) {
        const auto integer = value.get<int64_t>();
        if (0 <= integer && integer <= maximum)
            return static_cast<int32_t>(integer);
    }
    throw std::invalid_argument(std::string("Invalid NLLB-MoE runtime dimension: ") + name);
}

} // namespace trtmc::nllb_moe
