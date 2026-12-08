/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/focalnet/runtime/config.h"

#include "families/focalnet/runtime/image_preprocess.h"

#include <algorithm>
#include <nlohmann/json.hpp>
#include <set>
#include <stdexcept>

namespace trtmc::focalnet {
namespace {

void require_integer(const nlohmann::json& json, const char* name, std::uint32_t expected) {
    const auto& value = json.at(name);
    if (!value.is_number_unsigned() || value.get<std::uint64_t>() != expected)
        throw std::runtime_error(std::string("focalnet runtime.json has invalid ") + name);
}

} // namespace

RuntimeConfig parse_config(std::string_view data) {
    if (std::find(data.begin(), data.end(), '\0') != data.end())
        throw std::runtime_error("focalnet runtime.json contains a raw NUL");
    std::set<std::string> keys;
    const auto json = nlohmann::json::parse(
        data.begin(), data.end(),
        [&](int depth, nlohmann::json::parse_event_t event, const nlohmann::json& value) {
            if (depth == 1 && event == nlohmann::json::parse_event_t::key &&
                !keys.insert(value.get<std::string>()).second)
                throw std::runtime_error("focalnet runtime.json contains a duplicate key");
            return true;
        });
    if (!json.is_object() || json.size() != 5)
        throw std::runtime_error("focalnet runtime.json must contain exactly the supported fields");
    RuntimeConfig config;
    require_integer(json, "input_image_h", kImageSize);
    require_integer(json, "input_image_w", kImageSize);
    require_integer(json, "num_classes", 1000);
    config.num_classes = 1000;
    config.labels = json.at("labels").get<std::vector<std::string>>();
    config.vocabulary_id = json.at("vocabulary_id").get<std::string>();
    if (config.labels.size() != 1000 || config.vocabulary_id != "microsoft/focalnet-tiny" ||
        std::any_of(config.labels.begin(), config.labels.end(), [](const auto& label) {
            return label.empty() || label.find('\0') != std::string::npos;
        }))
        throw std::runtime_error("focalnet runtime.json has invalid class metadata");
    return config;
}

} // namespace trtmc::focalnet
