/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/swiftformer/runtime/runtime_config.h"

#include <algorithm>
#include <cmath>
#include <nlohmann/json.hpp>
#include <set>
#include <stdexcept>

namespace trtmc::swiftformer {
namespace {

// Pillow's filter number for bilinear, the only resize this family reproduces.
constexpr std::int32_t kBilinear = 2;

std::vector<float> triple(const nlohmann::json& json, const char* name, double minimum) {
    const auto& entries = json.at(name);
    if (!entries.is_array() || entries.size() != 3)
        throw std::runtime_error(std::string("swiftformer runtime.json has invalid ") + name);
    std::vector<float> values;
    for (const auto& entry : entries) {
        if (!entry.is_number())
            throw std::runtime_error(std::string("swiftformer runtime.json has invalid ") + name);
        const auto value = entry.get<double>();
        if (!std::isfinite(value) || value < minimum || value > 1.0)
            throw std::runtime_error(std::string("swiftformer runtime.json has invalid ") + name);
        values.push_back(static_cast<float>(value));
    }
    return values;
}

void require_integer(const nlohmann::json& json, const char* name, std::uint32_t expected) {
    const auto& value = json.at(name);
    if (!value.is_number_unsigned() || value.get<std::uint64_t>() != expected)
        throw std::runtime_error(std::string("swiftformer runtime.json has invalid ") + name);
}

} // namespace

RuntimeConfig parse_runtime_config(std::string_view data) {
    if (data.find('\0') != std::string_view::npos)
        throw std::runtime_error("swiftformer runtime.json contains a NUL byte");
    std::set<std::string> keys;
    using Event = nlohmann::json::parse_event_t;
    const auto check_key = [&keys](int depth, Event event, nlohmann::json& parsed) {
        if (event == Event::object_start && depth != 0)
            throw std::runtime_error("swiftformer runtime.json contains a nested object");
        if (event == Event::key && !keys.insert(parsed.get<std::string>()).second)
            throw std::runtime_error("swiftformer runtime.json contains a duplicate key");
        return true;
    };
    const auto json = nlohmann::json::parse(data.begin(), data.end(), check_key);
    RuntimeConfig config;
    require_integer(json, "input_image_h", 224);
    require_integer(json, "input_image_w", 224);
    require_integer(json, "resample", kBilinear);
    require_integer(json, "num_classes", 1000);
    config.preprocess.image_mean = triple(json, "image_mean", 0.0);
    config.preprocess.image_std = triple(json, "image_std", 1e-6);
    config.num_classes = 1000;
    config.labels = json.at("labels").get<std::vector<std::string>>();
    config.vocabulary_id = json.at("vocabulary_id").get<std::string>();
    if (config.labels.size() != 1000 || config.vocabulary_id != "MBZUAI/swiftformer-xs" ||
        std::any_of(config.labels.begin(), config.labels.end(),
                    [](const auto& label) { return label.empty(); }))
        throw std::runtime_error("swiftformer runtime.json has invalid class metadata");
    return config;
}

} // namespace trtmc::swiftformer
