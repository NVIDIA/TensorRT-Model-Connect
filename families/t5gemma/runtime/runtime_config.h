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

namespace trtmc::t5gemma {

struct RuntimeConfig {
    std::int32_t sequence_length;
    std::int32_t kv_width;
    std::int32_t decoder_layers;
    std::int32_t vocab_size;
    std::int32_t decoder_start;
    std::int32_t pad;
    std::vector<std::int32_t> eos;
};

inline std::int32_t config_integer(const nlohmann::json& value, const char* name,
                                   std::int32_t minimum, std::int32_t maximum) {
    if (!value.is_number_unsigned() || value > maximum || value < minimum)
        throw std::invalid_argument(std::string("T5Gemma runtime field out of range: ") + name);
    return value.get<std::int32_t>();
}

inline RuntimeConfig parse_runtime_config(std::string_view text) {
    using Json = nlohmann::json;
    std::unordered_set<std::string> fields;
    const auto json = Json::parse(text, [&](int, auto event, const auto& value) {
        if (event == Json::parse_event_t::key &&
            !fields.insert(value.template get<std::string>()).second)
            throw std::invalid_argument("Duplicate T5Gemma runtime configuration field");
        return true;
    });
    if (!json.is_object() || json.size() != 7)
        throw std::invalid_argument("T5Gemma runtime.json requires seven fields");
    auto field = [&](const char* name, std::int32_t minimum, std::int32_t maximum) {
        return config_integer(json.at(name), name, minimum, maximum);
    };
    constexpr auto maximum = std::numeric_limits<std::int32_t>::max();
    const auto vocab = field("vocab_size", 1, maximum);
    const auto& eos = json.at("eos_token_ids");
    if (!eos.is_array() || eos.empty() || eos.size() > static_cast<std::size_t>(vocab))
        throw std::invalid_argument("T5Gemma requires at least one EOS token ID");
    auto cfg = RuntimeConfig{
        field("sequence_length", 1, 512),
        field("kv_width", 1, maximum),
        field("decoder_layers", 1, maximum),
        vocab,
        field("decoder_start_token_id", 0, vocab - 1),
        field("pad_token_id", 0, vocab - 1),
        {},
    };
    for (const auto& value : eos)
        cfg.eos.push_back(config_integer(value, "eos_token_ids", 0, vocab - 1));
    return cfg;
}

} // namespace trtmc::t5gemma
