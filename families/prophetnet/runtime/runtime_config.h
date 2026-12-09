/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstdint>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string_view>

namespace trtmc::prophetnet {

struct RuntimeConfig {
    std::int32_t width;
    std::int32_t vocab;
    std::int32_t capacity;
    std::int32_t pad;
    std::int32_t eos;
    std::int32_t decoder_start;
    std::int32_t default_new_tokens;
};

inline RuntimeConfig read_config(std::string_view data) {
    const auto json = nlohmann::json::parse(data);
    if (!json.is_object() || json.size() != 7)
        throw std::invalid_argument("Invalid ProphetNet runtime fields");
    const auto number = [&](const char* field, std::uint64_t low, std::uint64_t high) {
        const auto& value = json.at(field);
        if (!value.is_number_unsigned() || value.get<std::uint64_t>() < low ||
            value.get<std::uint64_t>() > high)
            throw std::invalid_argument(std::string("Invalid ProphetNet runtime field: ") + field);
        return value.get<std::int32_t>();
    };
    const auto vocab = number("vocab", 4, 65536);
    const auto capacity = number("capacity", 1, 510);
    return {number("width", 1, 1024),
            vocab,
            capacity,
            number("pad", 0, 0),
            number("eos", 1, vocab - 1),
            number("decoder_start", 0, vocab - 1),
            number("default_new_tokens", 1, capacity)};
}

} // namespace trtmc::prophetnet
