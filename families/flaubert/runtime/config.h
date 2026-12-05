/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>
#include <nlohmann/json.hpp>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>

namespace trtmc::flaubert {

struct Config {
    std::int32_t length;
    std::int32_t vocabulary;
    std::int32_t pad;
    std::int32_t mask;
};

inline Config parse_runtime_config(std::string_view data) {
    using Json = nlohmann::json;
    std::set<std::string> keys;
    const auto check_key = [&keys](int depth, Json::parse_event_t event, Json& value) {
        if (depth == 1 && event == Json::parse_event_t::key) {
            const auto& key = value.get_ref<const std::string&>();
            if (!keys.insert(key).second)
                throw std::invalid_argument("Duplicate FlauBERT runtime field: " + key);
        }
        return true;
    };
    const auto metadata = Json::parse(data, check_key);
    if (!metadata.is_object() || metadata.size() != 4)
        throw std::invalid_argument("Unexpected FlauBERT runtime configuration schema");

    const auto integer = [&metadata](const char* key, std::int32_t minimum, std::int32_t maximum) {
        const auto& field = metadata.at(key);
        if (!field.is_number_unsigned() || field.get<std::uint64_t>() > std::uint64_t(maximum) ||
            field.get<std::uint64_t>() < std::uint64_t(minimum)) {
            throw std::invalid_argument(std::string("Invalid FlauBERT runtime field: ") + key);
        }
        return field.get<std::int32_t>();
    };
    const auto vocab = integer("vocab_size", 2, 262144);
    const Config config{integer("sequence_length", 2, 512), vocab,
                        integer("pad_token_id", 0, vocab - 1),
                        integer("mask_token_id", 0, vocab - 1)};
    if (config.pad == config.mask)
        throw std::invalid_argument("FlauBERT pad and mask IDs must differ");
    return config;
}

} // namespace trtmc::flaubert
