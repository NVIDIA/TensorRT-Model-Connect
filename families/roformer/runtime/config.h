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

namespace trtmc::roformer {

struct RuntimeConfig {
    std::int32_t sequence_length{0};
    std::int32_t vocab_size{0};
    std::int32_t pad_token_id{0};
    std::int32_t unk_token_id{1};
    std::int32_t cls_token_id{2};
    std::int32_t sep_token_id{3};
    std::int32_t mask_token_id{4};
    std::string vocabulary_id{"roformer"};
};

inline RuntimeConfig parse_runtime_config(std::string_view data) {
    if (data.find('\0') != std::string_view::npos)
        throw std::invalid_argument("RoFormer runtime.json contains a raw NUL byte");

    using Json = nlohmann::json;
    std::set<std::string> keys;
    const auto check_key = [&keys](int depth, Json::parse_event_t event, Json& value) {
        if (depth == 1 && event == Json::parse_event_t::key) {
            const auto& key = value.get_ref<const std::string&>();
            if (!keys.insert(key).second)
                throw std::invalid_argument("Duplicate RoFormer runtime field: " + key);
        }
        return true;
    };

    Json metadata;
    try {
        metadata = Json::parse(data.begin(), data.end(), check_key);
    } catch (const Json::exception& error) {
        throw std::invalid_argument(std::string("Invalid RoFormer runtime.json: ") + error.what());
    }
    if (!metadata.is_object() || metadata.size() != 8)
        throw std::invalid_argument("Unexpected RoFormer runtime.json schema");

    const auto integer = [&metadata](const char* key, std::int32_t minimum, std::int32_t maximum) {
        const auto found = metadata.find(key);
        if (found == metadata.end() || !found->is_number_unsigned())
            throw std::invalid_argument(std::string("Invalid RoFormer runtime field: ") + key);
        const auto raw = found->get<std::uint64_t>();
        if (raw < static_cast<std::uint64_t>(minimum) || raw > static_cast<std::uint64_t>(maximum))
            throw std::invalid_argument(std::string("Out-of-range RoFormer runtime field: ") + key);
        return static_cast<std::int32_t>(raw);
    };

    const auto vocab = integer("vocab_size", 5, 262144);
    RuntimeConfig config;
    config.sequence_length = integer("sequence_length", 2, 16384);
    config.vocab_size = vocab;
    if (static_cast<std::uint64_t>(config.sequence_length) *
            static_cast<std::uint64_t>(config.vocab_size) >
        67108864ULL) {
        throw std::invalid_argument("RoFormer logits tensor exceeds runtime element budget");
    }
    config.pad_token_id = integer("pad_token_id", 0, vocab - 1);
    config.unk_token_id = integer("unk_token_id", 0, vocab - 1);
    config.cls_token_id = integer("cls_token_id", 0, vocab - 1);
    config.sep_token_id = integer("sep_token_id", 0, vocab - 1);
    config.mask_token_id = integer("mask_token_id", 0, vocab - 1);

    const auto vocab_id_it = metadata.find("vocabulary_id");
    if (vocab_id_it == metadata.end() || !vocab_id_it->is_string())
        throw std::invalid_argument("Invalid RoFormer runtime field: vocabulary_id");
    config.vocabulary_id = vocab_id_it->get<std::string>();
    if (config.vocabulary_id.empty())
        throw std::invalid_argument("RoFormer vocabulary_id must be non-empty");

    const std::set<std::int32_t> specials{config.pad_token_id, config.unk_token_id,
                                          config.cls_token_id, config.sep_token_id,
                                          config.mask_token_id};
    if (specials.size() != 5)
        throw std::invalid_argument("RoFormer special token IDs must be distinct");

    return config;
}

} // namespace trtmc::roformer
