/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/deepseek_vl/runtime/runtime_config.h"

#include "families/deepseek_vl/runtime/geometry.h"

#include <algorithm>
#include <array>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <unordered_set>

namespace trtmc::deepseek_vl {
namespace {

std::int32_t read_int(const nlohmann::json& values, const char* name, std::int32_t maximum) {
    const auto& value = values.at(name);
    if (!value.is_number_unsigned() || value.get<std::uint64_t>() == 0 ||
        value.get<std::uint64_t>() > static_cast<std::uint64_t>(maximum))
        throw std::runtime_error(std::string("DeepSeek-VL invalid runtime field: ") + name);
    return value.get<std::int32_t>();
}

} // namespace

RuntimeConfig parse_runtime_config(std::string_view document) {
    using Event = nlohmann::json::parse_event_t;
    if (document.find('\0') != std::string_view::npos)
        throw std::invalid_argument("DeepSeek-VL runtime configuration contains a NUL byte");
    constexpr std::array<std::string_view, 4> fields{
        "format_version",
        "precision",
        "max_sequence_length",
        "max_new_tokens",
    };
    std::unordered_set<std::string> keys;
    const auto values = nlohmann::json::parse(document, [&](int depth, Event event,
                                                            nlohmann::json& value) {
        if (depth > 1 || event == Event::array_start ||
            (event == Event::object_start && depth != 0))
            throw std::invalid_argument("DeepSeek-VL runtime configuration must be a flat object");
        if (event == Event::key) {
            const auto& key = value.get_ref<const std::string&>();
            if (std::find(fields.begin(), fields.end(), key) == fields.end())
                throw std::invalid_argument("DeepSeek-VL unknown runtime field: " + key);
            if (!keys.insert(key).second)
                throw std::invalid_argument("DeepSeek-VL duplicate runtime field: " + key);
        }
        return true;
    });
    if (!values.is_object())
        throw std::invalid_argument("DeepSeek-VL runtime configuration must be a flat object");
    if (read_int(values, "format_version", 1) != 1 || values.at("precision") != "fp16")
        throw std::invalid_argument("DeepSeek-VL requires its FP16 bundle format");
    const auto capacity = read_int(values, "max_sequence_length", kMaximumContext);
    if (capacity <= kImageTokens)
        throw std::invalid_argument("DeepSeek-VL runtime context must fit the image");
    return {capacity, read_int(values, "max_new_tokens", capacity - kImageTokens)};
}

} // namespace trtmc::deepseek_vl
