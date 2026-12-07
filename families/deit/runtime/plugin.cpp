/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/deit/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <array>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace trtmc::deit {
namespace {

std::vector<char> require_section(const BundleReader& bundle, const char* name) {
    const auto* section = bundle.find_section(name);
    if (section == nullptr || section->length == 0)
        throw std::runtime_error("bundle section is missing or empty: " + std::string(name));
    return bundle.read_section(name);
}

std::int32_t positive_size(const nlohmann::json& json, const char* name) {
    const auto& value = json.at(name);
    if (!value.is_number_integer())
        throw std::runtime_error(std::string("deit runtime.json requires an integer ") + name);
    const auto size = value.get<double>();
    if (size < 1 || size > std::numeric_limits<std::int32_t>::max())
        throw std::runtime_error(std::string("deit runtime.json has out-of-range ") + name);
    return static_cast<std::int32_t>(size);
}

nlohmann::json read_runtime_json(const std::vector<char>& data) {
    using Json = nlohmann::json;
    std::vector<std::unordered_set<std::string>> object_keys;
    const auto unique_keys = [&](int, Json::parse_event_t event, Json& value) {
        switch (event) {
        case Json::parse_event_t::object_start:
            object_keys.emplace_back();
            break;
        case Json::parse_event_t::key:
            if (!object_keys.back().insert(value.get_ref<const std::string&>()).second)
                throw std::runtime_error("deit runtime.json contains a duplicate key");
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

DeitRuntimeConfig parse_config(const std::vector<char>& data) {
    const auto json = read_runtime_json(data);
    DeitRuntimeConfig config;
    config.preprocess.image_size = positive_size(json, "image_size");
    config.preprocess.resize_size = positive_size(json, "resize_size");
    config.preprocess.image_mean = json.at("image_mean").get<std::array<float, 3>>();
    config.preprocess.image_std = json.at("image_std").get<std::array<float, 3>>();
    config.labels = json.at("labels").get<std::vector<std::string>>();
    config.vocabulary_id = json.at("vocabulary_id").get<std::string>();
    validate_deit_preprocess_config(config.preprocess);
    if (config.labels.empty() ||
        config.labels.size() > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::runtime_error("deit runtime.json has invalid class labels");
    }
    config.num_classes = static_cast<std::int32_t>(config.labels.size());
    return config;
}

std::string require_task(const BundleReader& bundle) {
    const auto& task = bundle.info().task;
    if (task != internal::IImageToClassScores::kTask)
        throw std::runtime_error("deit bundle declares an unsupported task: " + task);
    return task;
}

} // namespace
} // namespace trtmc::deit

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("deit does not support --kv-cache-size");
    const auto config_data = trtmc::deit::require_section(context.reader, "runtime.json");
    const auto plan = trtmc::deit::require_section(context.reader, "model.plan");

    auto config = trtmc::deit::parse_config(config_data);
    auto primary_task = trtmc::deit::require_task(context.reader);
    trtmc::ModuleCreateOptions options{};
    auto engine = context.backend.create_module(plan.data(), plan.size(), options);
    if (!engine || !engine->ok())
        throw std::runtime_error("deit engine failed to load");
    return new trtmc::DeitPipeline(std::move(engine), std::move(config), std::move(primary_task));
}
