/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/poolformer/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <nlohmann/json.hpp>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

namespace trtmc::poolformer {
namespace {

const std::set<std::string> kExpectedFields{
    "image_size", "resize_shortest_edge", "image_mean", "image_std", "labels", "vocabulary_id",
};

std::vector<char> require_section(const BundleReader& bundle, const char* name) {
    const auto* section = bundle.find_section(name);
    if (section == nullptr || section->length == 0)
        throw std::runtime_error("poolformer bundle section is missing or empty: " +
                                 std::string(name));
    return bundle.read_section(name);
}

std::int32_t positive_int(const nlohmann::json& json, const char* name) {
    const auto& value = json.at(name);
    if (!value.is_number_integer())
        throw std::runtime_error(std::string("poolformer runtime.json requires integer ") + name);
    const bool fits = (value.is_number_unsigned() && value.get<std::uint64_t>() >= 1 &&
                       value.get<std::uint64_t>() <=
                           static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())) ||
                      (!value.is_number_unsigned() && value.get<std::int64_t>() >= 1 &&
                       value.get<std::int64_t>() <= std::numeric_limits<std::int32_t>::max());
    if (!fits)
        throw std::runtime_error(std::string("poolformer runtime.json has out-of-range ") + name);
    return static_cast<std::int32_t>(value.get<std::int64_t>());
}

nlohmann::json parse_runtime_json(const std::vector<char>& data) {
    const std::string_view text(data.data(), data.size());
    if (text.find('\0') != std::string_view::npos)
        throw std::runtime_error("poolformer runtime.json contains raw NUL byte");
    using Json = nlohmann::json;
    std::vector<std::unordered_set<std::string>> object_keys;
    const auto unique_keys = [&](int, Json::parse_event_t event, Json& value) {
        switch (event) {
        case Json::parse_event_t::object_start:
            object_keys.emplace_back();
            break;
        case Json::parse_event_t::key:
            if (!object_keys.back().insert(value.get_ref<const std::string&>()).second)
                throw std::runtime_error("poolformer runtime.json contains a duplicate key");
            break;
        case Json::parse_event_t::object_end:
            object_keys.pop_back();
            break;
        default:
            break;
        }
        return true;
    };
    return Json::parse(data.begin(), data.end(), unique_keys);
}

std::array<float, 3> read_rgb_stats(const nlohmann::json& json, const char* key) {
    const auto& values = json.at(key);
    std::array<float, 3> stats{};
    if (!values.is_array() || values.size() != stats.size())
        throw std::runtime_error(std::string("poolformer runtime.json requires three values for ") +
                                 key);
    for (std::size_t i = 0; i < stats.size(); ++i) {
        if (!values[i].is_number())
            throw std::runtime_error(std::string("poolformer runtime.json requires numeric ") +
                                     key);
        const auto value = values[i].get<double>();
        if (!std::isfinite(value) || std::abs(value) > std::numeric_limits<float>::max())
            throw std::runtime_error(std::string("poolformer runtime.json has out-of-range ") +
                                     key);
        stats[i] = static_cast<float>(value);
    }
    return stats;
}

RuntimeConfig parse_config(const std::vector<char>& data) {
    const auto json = parse_runtime_json(data);
    if (!json.is_object())
        throw std::runtime_error("poolformer runtime.json must be an object");
    std::set<std::string> fields;
    for (const auto& item : json.items())
        fields.insert(item.key());
    if (fields != kExpectedFields)
        throw std::runtime_error("poolformer runtime.json has an unexpected field set");

    RuntimeConfig config;
    config.preprocess.image_size = positive_int(json, "image_size");
    config.preprocess.resize_shortest_edge = positive_int(json, "resize_shortest_edge");
    config.preprocess.image_mean = read_rgb_stats(json, "image_mean");
    config.preprocess.image_std = read_rgb_stats(json, "image_std");
    if (!json.at("labels").is_array())
        throw std::runtime_error("poolformer runtime.json labels must be a list");
    config.labels = json.at("labels").get<std::vector<std::string>>();
    if (!json.at("vocabulary_id").is_string())
        throw std::runtime_error("poolformer runtime.json vocabulary_id must be a string");
    config.vocabulary_id = json.at("vocabulary_id").get<std::string>();

    validate_preprocess_config(config.preprocess);
    if (config.labels.empty() ||
        config.labels.size() > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::runtime_error("poolformer runtime.json has invalid class labels");
    }
    if (config.vocabulary_id.empty() &&
        std::any_of(config.labels.begin(), config.labels.end(),
                    [](const std::string& label) { return label.empty(); })) {
        throw std::runtime_error(
            "poolformer runtime.json requires names for classes without a vocabulary");
    }
    config.num_classes = static_cast<std::int32_t>(config.labels.size());
    return config;
}

std::string require_task(const BundleReader& bundle) {
    const auto& task = bundle.info().task;
    if (task != internal::IImageToClassScores::kTask)
        throw std::runtime_error("poolformer bundle declares an unsupported task: " + task);
    return task;
}

} // namespace
} // namespace trtmc::poolformer

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("poolformer does not support --kv-cache-size");
    const auto config_data = trtmc::poolformer::require_section(context.reader, "runtime.json");
    const auto plan = trtmc::poolformer::require_section(context.reader, "model.plan");

    auto config = trtmc::poolformer::parse_config(config_data);
    auto primary_task = trtmc::poolformer::require_task(context.reader);
    trtmc::ModuleCreateOptions options{};
    auto engine = context.backend.create_module(plan.data(), plan.size(), options);
    if (!engine || !engine->ok())
        throw std::runtime_error("poolformer engine failed to load");
    return new trtmc::poolformer::PoolFormerModel(std::move(engine), std::move(config),
                                                  std::move(primary_task));
}
