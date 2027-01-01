/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/cpmant/runtime/runtime_config.h"

#include <limits>
#include <nlohmann/json.hpp>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_set>

namespace trtmc::cpmant {
namespace {

const std::set<std::string> kRuntimeFields{
    "vocab_size", "num_hidden_layers", "num_attention_heads", "head_dim",     "max_cache_length",
    "precision",  "prompt_length",     "bos_token_id",        "eos_token_id",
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
        throw std::runtime_error(std::string("CPM-Ant runtime.json '") + name +
                                 "' must be an integer >= " + std::to_string(low));
    return static_cast<std::int32_t>(value.get<std::int64_t>());
}

void require_text_section(std::string_view text, std::string_view section) {
    if (text.find('\0') != std::string_view::npos)
        throw std::runtime_error("CPM-Ant " + std::string(section) + " contains a raw NUL byte");
}

nlohmann::json parse_unique_object(std::string_view text) {
    require_text_section(text, "runtime.json");
    std::vector<std::unordered_set<std::string>> keys;
    const auto reject_repeated_keys = [&](int, nlohmann::json::parse_event_t event,
                                          nlohmann::json& parsed) {
        if (event == nlohmann::json::parse_event_t::object_start)
            keys.emplace_back();
        else if (event == nlohmann::json::parse_event_t::object_end)
            keys.pop_back();
        else if (event == nlohmann::json::parse_event_t::key &&
                 !keys.back().insert(parsed.get<std::string>()).second)
            throw std::runtime_error("CPM-Ant runtime.json repeats the key '" +
                                     parsed.get<std::string>() + "'");
        return true;
    };
    try {
        return nlohmann::json::parse(text.begin(), text.end(), reject_repeated_keys);
    } catch (const nlohmann::json::exception& error) {
        throw std::runtime_error(std::string("CPM-Ant runtime.json is not JSON: ") + error.what());
    }
}

} // namespace

RuntimeConfig parse_runtime_config(std::string_view text) {
    const auto json = parse_unique_object(text);
    if (!json.is_object())
        throw std::runtime_error("CPM-Ant runtime.json must be an object");
    std::set<std::string> fields;
    for (const auto& item : json.items())
        fields.insert(item.key());
    if (fields != kRuntimeFields)
        throw std::runtime_error("CPM-Ant runtime.json has an unexpected field set");
    const auto& precision = json.at("precision");
    if (!precision.is_string() ||
        (precision.get<std::string>() != "fp32" && precision.get<std::string>() != "fp16"))
        throw std::runtime_error("CPM-Ant runtime.json precision must be fp16 or fp32");
    RuntimeConfig config{
        integer_in(json.at("vocab_size"), 1, "vocab_size"),
        integer_in(json.at("num_hidden_layers"), 1, "num_hidden_layers"),
        integer_in(json.at("num_attention_heads"), 1, "num_attention_heads"),
        integer_in(json.at("head_dim"), 1, "head_dim"),
        integer_in(json.at("max_cache_length"), 1, "max_cache_length"),
        integer_in(json.at("prompt_length"), 1, "prompt_length"),
        integer_in(json.at("bos_token_id"), 1, "bos_token_id"),
        integer_in(json.at("eos_token_id"), 1, "eos_token_id"),
        precision.get<std::string>() == "fp16" ? CachePrecision::kFloat16
                                               : CachePrecision::kFloat32,
    };
    if (config.max_cache_length > 2048 || config.prompt_length >= config.max_cache_length ||
        config.num_layers > 128 || config.num_heads > 128 || config.head_dim > 256 ||
        config.vocab_size > 1000000 || config.eos_token_id >= config.vocab_size ||
        config.bos_token_id >= config.vocab_size || config.bos_token_id == config.eos_token_id)
        throw std::runtime_error("CPM-Ant runtime.json has invalid model dimensions or token IDs");
    return config;
}

std::vector<std::string> parse_vocabulary(std::string_view text, const RuntimeConfig& config) {
    require_text_section(text, "vocabulary.json");
    try {
        const auto array = nlohmann::json::parse(text.begin(), text.end());
        if (!array.is_array() || array.size() != static_cast<std::size_t>(config.vocab_size))
            throw std::runtime_error("CPM-Ant vocabulary size does not match the engine");
        auto words = array.get<std::vector<std::string>>();
        if (words[0] != "<pad>" || words[static_cast<std::size_t>(config.bos_token_id)] != "<s>" ||
            words[static_cast<std::size_t>(config.eos_token_id)] != "</s>")
            throw std::runtime_error("CPM-Ant vocabulary has invalid special token IDs");
        return words;
    } catch (const nlohmann::json::exception& error) {
        throw std::runtime_error(std::string("CPM-Ant vocabulary.json is invalid: ") +
                                 error.what());
    }
}

} // namespace trtmc::cpmant
