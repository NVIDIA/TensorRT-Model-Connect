/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/ctrl/runtime/runtime_config.h"

#include <limits>
#include <nlohmann/json.hpp>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_set>

namespace trtmc::ctrl {
namespace {

const std::set<std::string> kRuntimeFields{
    "vocab_size",       "num_hidden_layers", "num_attention_heads", "head_dim",
    "max_cache_length", "precision",         "eos_token_ids",
};

// A JSON integer inside [low, high]; checked before the conversion, so a fraction or an
// out-of-range value is refused rather than truncated or wrapped.
std::int32_t integer_in(const nlohmann::json& value, std::int64_t low, const char* name) {
    const bool fits = (value.is_number_unsigned() &&
                       value.get<std::uint64_t>() <=
                           static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max()) &&
                       static_cast<std::int64_t>(value.get<std::uint64_t>()) >= low) ||
                      (value.is_number_integer() && !value.is_number_unsigned() &&
                       value.get<std::int64_t>() >= low &&
                       value.get<std::int64_t>() <= std::numeric_limits<std::int32_t>::max());
    if (!fits)
        throw std::runtime_error(std::string("CTRL runtime.json '") + name +
                                 "' must be an integer >= " + std::to_string(low));
    return static_cast<std::int32_t>(value.get<std::int64_t>());
}

nlohmann::json parse_unique_object(std::string_view text) {
    std::vector<std::unordered_set<std::string>> keys;
    const auto reject_repeated_keys = [&](int, nlohmann::json::parse_event_t event,
                                          nlohmann::json& parsed) {
        if (event == nlohmann::json::parse_event_t::object_start)
            keys.emplace_back();
        else if (event == nlohmann::json::parse_event_t::object_end)
            keys.pop_back();
        else if (event == nlohmann::json::parse_event_t::key &&
                 !keys.back().insert(parsed.get<std::string>()).second)
            throw std::runtime_error("CTRL runtime.json repeats the key '" +
                                     parsed.get<std::string>() + "'");
        return true;
    };
    try {
        return nlohmann::json::parse(text.begin(), text.end(), reject_repeated_keys);
    } catch (const nlohmann::json::exception& error) {
        throw std::runtime_error(std::string("CTRL runtime.json is not JSON: ") + error.what());
    }
}

} // namespace

RuntimeConfig parse_runtime_config(std::string_view text) {
    const auto json = parse_unique_object(text);
    if (!json.is_object())
        throw std::runtime_error("CTRL runtime.json must be an object");
    std::set<std::string> fields;
    for (const auto& item : json.items())
        fields.insert(item.key());
    if (fields != kRuntimeFields)
        throw std::runtime_error("CTRL runtime.json has an unexpected field set");
    // The build precision; the engine's cache and logits are float32 in every precision.
    static const std::set<std::string> kPrecisions{"fp32", "fp16", "bf16"};
    if (!json.at("precision").is_string() ||
        kPrecisions.count(json.at("precision").get<std::string>()) == 0)
        throw std::runtime_error("CTRL runtime.json precision must be fp32, fp16 or bf16");
    RuntimeConfig config{
        integer_in(json.at("vocab_size"), 1, "vocab_size"),
        integer_in(json.at("num_hidden_layers"), 1, "num_hidden_layers"),
        integer_in(json.at("num_attention_heads"), 1, "num_attention_heads"),
        integer_in(json.at("head_dim"), 1, "head_dim"),
        integer_in(json.at("max_cache_length"), 1, "max_cache_length"),
        {},
    };
    const auto& eos = json.at("eos_token_ids");
    if (!eos.is_array())
        throw std::runtime_error("CTRL runtime.json 'eos_token_ids' must be a list");
    std::unordered_set<std::int32_t> unique_eos;
    for (const auto& value : eos) {
        const auto id = integer_in(value, 0, "eos_token_ids");
        if (id >= config.vocab_size)
            throw std::runtime_error("CTRL runtime.json EOS id is outside the vocabulary");
        if (!unique_eos.insert(id).second)
            throw std::runtime_error("CTRL runtime.json repeats an EOS id");
        config.eos_token_ids.push_back(id);
    }
    return config;
}

} // namespace trtmc::ctrl
