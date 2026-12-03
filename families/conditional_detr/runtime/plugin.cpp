/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/conditional_detr/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>

namespace trtmc::conditional_detr {
namespace {

std::vector<char> require_section(const BundleReader& bundle, const char* name) {
    const auto* section = bundle.find_section(name);
    if (section == nullptr || section->length == 0)
        throw std::runtime_error(std::string("Missing Conditional DETR bundle section: ") + name);
    return bundle.read_section(name);
}

nlohmann::json parse_unique_json(const std::vector<char>& data) {
    using Event = nlohmann::json::parse_event_t;
    std::vector<std::unordered_set<std::string>> keys;
    return nlohmann::json::parse(
        data.begin(), data.end(), [&keys](int, Event event, nlohmann::json& value) {
            if (event == Event::object_start)
                keys.emplace_back();
            else if (event == Event::object_end)
                keys.pop_back();
            else if (event == Event::key && !keys.back().insert(value.get<std::string>()).second)
                throw std::invalid_argument(
                    "Conditional DETR runtime.json contains a duplicate key");
            return true;
        });
}

std::int32_t positive_dimension(const nlohmann::json& json, const char* name) {
    const auto& value = json.at(name);
    if (!value.is_number_unsigned())
        throw std::invalid_argument(std::string("Conditional DETR requires integer ") + name);
    const auto dimension = value.get<std::uint64_t>();
    if (dimension == 0 || dimension > std::numeric_limits<std::int32_t>::max())
        throw std::invalid_argument(std::string("Invalid Conditional DETR dimension: ") + name);
    return static_cast<std::int32_t>(dimension);
}

PreprocessConfig parse_config(const nlohmann::json& json) {
    PreprocessConfig config;
    config.input_image_h = positive_dimension(json, "input_image_h");
    config.input_image_w = positive_dimension(json, "input_image_w");
    config.shortest_edge = positive_dimension(json, "shortest_edge");
    config.longest_edge = positive_dimension(json, "longest_edge");
    config.image_mean = json.at("image_mean").get<std::vector<float>>();
    config.image_std = json.at("image_std").get<std::vector<float>>();
    if (config.longest_edge < config.shortest_edge || config.longest_edge > 1333 ||
        config.input_image_h > config.longest_edge || config.input_image_w > config.longest_edge ||
        (std::min(config.input_image_h, config.input_image_w) < config.shortest_edge &&
         std::max(config.input_image_h, config.input_image_w) < config.longest_edge) ||
        config.image_mean.size() != 3 || config.image_std.size() != 3)
        throw std::runtime_error("Invalid Conditional DETR runtime image configuration");
    validate_preprocess_config(config);
    return config;
}

} // namespace
} // namespace trtmc::conditional_detr

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    using namespace trtmc::conditional_detr;
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("conditional_detr does not support --kv-cache-size");
    const auto data = require_section(context.reader, "runtime.json");
    const auto json = parse_unique_json(data);
    auto config = parse_config(json);
    const auto queries = positive_dimension(json, "num_queries");
    const auto classes = positive_dimension(json, "num_classes");
    const auto plan = require_section(context.reader, "engine.plan");
    auto engine = context.backend.create_module(plan.data(), plan.size(), {});
    return new Pipeline(std::move(engine), std::move(config), queries, classes);
}
