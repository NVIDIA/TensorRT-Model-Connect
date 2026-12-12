/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/blenderbot_small/runtime/bundle_json.h"

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

namespace trtmc::blenderbot_small {

struct RuntimeConfig {
    std::int32_t d_model;
    std::int32_t vocab_size;
    std::int32_t capacity;
    std::int32_t bos_token_id;
    std::int32_t pad_token_id;
    std::int32_t eos_token_id;
    std::int32_t decoder_start_token_id;
    std::optional<std::int32_t> forced_eos_token_id;
    std::int32_t default_new_tokens;
    std::int32_t min_length;
    std::int32_t no_repeat_ngram_size;
};

inline RuntimeConfig parse_runtime_config(std::string_view data) {
    const auto json = parse_bundle_json(data);
    if (!json.is_object() || json.size() != 11)
        throw std::invalid_argument("Invalid BlenderBot Small runtime field set");

    const auto read_u32 = [&](const char* key, std::int32_t low, std::int32_t high) {
        if (!json.contains(key))
            throw std::invalid_argument(std::string("Missing BlenderBot Small runtime field: ") +
                                        key);
        const auto& value = json.at(key);
        if (!value.is_number_unsigned())
            throw std::invalid_argument(std::string("Invalid BlenderBot Small runtime field: ") +
                                        key);
        const auto raw = value.get<std::uint64_t>();
        if (raw < static_cast<std::uint64_t>(low) || raw > static_cast<std::uint64_t>(high))
            throw std::invalid_argument(
                std::string("Out-of-range BlenderBot Small runtime field: ") + key);
        return static_cast<std::int32_t>(raw);
    };

    const auto d_model = read_u32("d_model", 4, 4096);
    const auto vocab_size = read_u32("vocab_size", 4, 250000);
    const auto capacity = read_u32("capacity", 2, 4096);
    const auto bos = read_u32("bos_token_id", 0, vocab_size - 1);
    const auto pad = read_u32("pad_token_id", 0, vocab_size - 1);
    const auto eos = read_u32("eos_token_id", 0, vocab_size - 1);
    if (bos == pad || bos == eos || pad == eos)
        throw std::invalid_argument("BlenderBot Small special token IDs must be distinct");
    const auto decoder_start = read_u32("decoder_start_token_id", 0, vocab_size - 1);

    std::optional<std::int32_t> forced_eos;
    if (!json.contains("forced_eos_token_id"))
        throw std::invalid_argument("Missing BlenderBot Small runtime field: forced_eos_token_id");
    if (!json.at("forced_eos_token_id").is_null())
        forced_eos = read_u32("forced_eos_token_id", 0, vocab_size - 1);

    const auto default_new_tokens = read_u32("default_new_tokens", 1, capacity);

    const auto min_length = read_u32("min_length", 0, 4097);
    const auto no_repeat_ngram_size = read_u32("no_repeat_ngram_size", 0, 4097);

    return {d_model,
            vocab_size,
            capacity,
            bos,
            pad,
            eos,
            decoder_start,
            forced_eos,
            default_new_tokens,
            min_length,
            no_repeat_ngram_size};
}

} // namespace trtmc::blenderbot_small
