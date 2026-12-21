/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "trtmc/runtime/tensor.h"

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace trtmc::kandinsky3 {

inline nlohmann::json parse_json(std::string_view text) {
    if (text.find('\0') != std::string_view::npos)
        throw std::invalid_argument("Kandinsky 3 JSON contains a raw NUL byte");
    std::vector<std::unordered_set<std::string>> keys;
    auto check_keys = [&](int, nlohmann::json::parse_event_t event, nlohmann::json& value) {
        using Event = nlohmann::json::parse_event_t;
        if (event == Event::object_start)
            keys.emplace_back();
        else if (event == Event::object_end)
            keys.pop_back();
        else if (event == Event::key && !keys.back().insert(value.get<std::string>()).second)
            throw std::invalid_argument("Duplicate Kandinsky 3 JSON key");
        return true;
    };
    return nlohmann::json::parse(text.begin(), text.end(), check_keys);
}

inline uint32_t bounded_integer(const nlohmann::json& value, uint32_t limit, const char* label) {
    if (!value.is_number_integer() || value.get<uint64_t>() >= limit)
        throw std::invalid_argument(std::string("Invalid Kandinsky 3 integer: ") + label);
    return value.get<uint32_t>();
}

struct RuntimeMetadata {
    int size;
    std::vector<float> alphas;
};

inline RuntimeMetadata parse_runtime(std::string_view text) {
    const auto json = parse_json(text);
    const auto size = bounded_integer(json.at("image_size"), 1025, "image_size");
    const auto& alphas = json.at("alphas_cumprod");
    if ((size != 512 && size != 1024) || !alphas.is_array() || alphas.size() != 1000)
        throw std::invalid_argument("Invalid Kandinsky 3 runtime configuration");
    RuntimeMetadata result{static_cast<int>(size), {}};
    result.alphas.reserve(alphas.size());
    double previous = 1.0;
    for (const auto& alpha : alphas) {
        if (!alpha.is_number())
            throw std::invalid_argument("Kandinsky 3 cumulative alpha must be numeric");
        const auto value = alpha.get<double>();
        if (!std::isfinite(value) || value <= 0.0 || value >= 1.0 || value > previous)
            throw std::invalid_argument("Invalid Kandinsky 3 cumulative alpha schedule");
        const auto narrowed = static_cast<float>(value);
        if (narrowed <= 0.0F || narrowed >= 1.0F)
            throw std::invalid_argument("Kandinsky 3 cumulative alpha is out of range in FP32");
        result.alphas.push_back(narrowed);
        previous = value;
    }
    return result;
}

inline void check_bindings(const std::vector<TensorInfo>& actual,
                           std::initializer_list<TensorInfo> expected, std::string_view engine) {
    if (actual.size() != expected.size())
        throw std::runtime_error("Unexpected Kandinsky 3 binding count: " + std::string(engine));
    for (const auto& binding : expected) {
        const auto found = std::find_if(actual.begin(), actual.end(), [&](const auto& input) {
            return input.name == binding.name;
        });
        if (found == actual.end() || found->shape != binding.shape || found->dtype != binding.dtype)
            throw std::runtime_error("Invalid Kandinsky 3 " + std::string(engine) +
                                     " binding: " + binding.name);
    }
}

} // namespace trtmc::kandinsky3
