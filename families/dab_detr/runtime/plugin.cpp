/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/dab_detr/runtime/normalization_json.h"
#include "families/dab_detr/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <utility>

namespace trtmc::dab_detr {
namespace {

std::vector<char> require_section(const BundleReader& bundle, const char* name) {
    const auto* section = bundle.find_section(name);
    if (section == nullptr || section->length == 0)
        throw std::runtime_error(std::string("Missing DAB-DETR bundle section: ") + name);
    return bundle.read_section(name);
}

std::int32_t positive_dimension(const nlohmann::json& json, const char* name) {
    const auto& value = json.at(name);
    if (!value.is_number_unsigned())
        throw std::invalid_argument(std::string("DAB-DETR requires integer ") + name);
    const auto dimension = value.get<std::uint64_t>();
    if (dimension == 0 || dimension > std::numeric_limits<std::int32_t>::max())
        throw std::invalid_argument(std::string("Invalid DAB-DETR dimension: ") + name);
    return static_cast<std::int32_t>(dimension);
}

PreprocessConfig parse_config(const nlohmann::json& json) {
    PreprocessConfig config;
    config.input_image_h = positive_dimension(json, "input_image_h");
    config.input_image_w = positive_dimension(json, "input_image_w");
    config.shortest_edge = positive_dimension(json, "shortest_edge");
    config.longest_edge = positive_dimension(json, "longest_edge");
    config.image_mean = normalization_channels(json.at("image_mean"));
    config.image_std = normalization_channels(json.at("image_std"));
    validate_preprocess_config(config);
    return config;
}

} // namespace
} // namespace trtmc::dab_detr

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    using namespace trtmc::dab_detr;
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("dab_detr does not support --kv-cache-size");
    const auto data = require_section(context.reader, "runtime.json");
    const auto json = parse_unique_json(data);
    auto config = parse_config(json);
    const auto queries = positive_dimension(json, "num_queries");
    const auto classes = positive_dimension(json, "num_classes");
    const auto plan = require_section(context.reader, "engine.plan");
    auto engine = context.backend.create_module(plan.data(), plan.size(), {});
    return new Pipeline(std::move(engine), std::move(config), queries, classes);
}
