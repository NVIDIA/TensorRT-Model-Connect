/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <algorithm>
#include <cstdint>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>

namespace trtmc::longt5 {

struct RuntimeConfig {
    std::int32_t source_limit;
    std::int32_t source_slots;
    std::int32_t target_limit;
    std::int32_t attention_width;
    std::int32_t decoder_layers;
    std::int32_t global_block_size;
    std::int32_t vocab_size;
    std::int32_t decoder_start;
    std::int32_t eos;
    std::int32_t pad;
};

inline RuntimeConfig parse_runtime_config(std::string_view input) {
    std::unordered_set<std::string> fields;
    const auto json = nlohmann::json::parse(input, [&](int, auto event, const auto& value) {
        if (event == nlohmann::json::parse_event_t::key &&
            !fields.insert(value.template get<std::string>()).second)
            throw std::invalid_argument("duplicate LongT5 runtime configuration field");
        return true;
    });
    if (!json.is_object() || json.size() != 10)
        throw std::invalid_argument("LongT5 runtime.json requires ten fields");
    auto integer = [&](const char* name, std::int32_t minimum, std::int32_t maximum) {
        const auto& value = json.at(name);
        if (!value.is_number_unsigned() || value < minimum || value > maximum)
            throw std::invalid_argument(std::string("LongT5 runtime field is out of range: ") +
                                        name);
        return value.get<std::int32_t>();
    };
    const auto source = integer("source_limit", 1, 4096);
    const auto slots = ((source + 127) / 128) * 128;
    const auto target = std::min(source, 1024);
    return {source,
            integer("source_slots", slots, slots),
            integer("target_limit", target, target),
            integer("attention_width", 768, 768),
            integer("decoder_layers", 12, 12),
            integer("global_block_size", 16, 16),
            integer("vocab_size", 32128, 32128),
            integer("decoder_start_token_id", 0, 0),
            integer("eos_token_id", 1, 1),
            integer("pad_token_id", 0, 0)};
}

} // namespace trtmc::longt5
