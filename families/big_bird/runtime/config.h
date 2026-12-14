/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/big_bird/runtime/attention.h"

#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string_view>

namespace trtmc::big_bird {

inline int parse_runtime_limit(std::string_view text) {
    using Json = nlohmann::json;
    bool seen = false;
    const auto check_key = [&seen](int depth, Json::parse_event_t event, Json& key) {
        if (event == Json::parse_event_t::key) {
            if (depth != 1 || seen || key != "max_sequence_length")
                throw std::invalid_argument("Duplicate or unknown BigBird runtime config key");
            seen = true;
        }
        return true;
    };
    const auto config = Json::parse(text, check_key);
    const auto& value = config.at("max_sequence_length");
    if (!value.is_number_unsigned() || value.get<std::uint64_t>() == 0 ||
        value.get<std::uint64_t>() > kMaxSequenceLength)
        throw std::invalid_argument("Invalid BigBird sequence limit");
    return value.get<int>();
}

} // namespace trtmc::big_bird
