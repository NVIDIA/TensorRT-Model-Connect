/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/lw_detr/runtime/normalization_json.h"
#include "families/lw_detr/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <cmath>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>

namespace trtmc::lw_detr {
namespace {

std::vector<char> require_section(const BundleReader& bundle, const char* name) {
    const auto* section = bundle.find_section(name);
    if (section == nullptr || section->length == 0)
        throw std::runtime_error(std::string("Missing LW-DETR bundle section: ") + name);
    return bundle.read_section(name);
}

std::int32_t positive_dimension(const nlohmann::json& json, const char* name) {
    const auto& value = json.at(name);
    if (!value.is_number_unsigned())
        throw std::invalid_argument(std::string("LW-DETR requires integer ") + name);
    const auto dimension = value.get<std::uint64_t>();
    if (dimension == 0 ||
        dimension > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max()))
        throw std::invalid_argument(std::string("Invalid LW-DETR dimension: ") + name);
    return static_cast<std::int32_t>(dimension);
}

float parse_threshold(const nlohmann::json& json) {
    const auto& value = json.at("score_threshold");
    if (!value.is_number())
        throw std::invalid_argument("LW-DETR score_threshold must be numeric");
    const double threshold = value.get<double>();
    if (!std::isfinite(threshold) || threshold < 0.0 || threshold > 1.0)
        throw std::invalid_argument("LW-DETR score_threshold must be in [0, 1]");
    return static_cast<float>(threshold);
}

PreprocessConfig parse_config(const nlohmann::json& json) {
    static const std::unordered_set<std::string> kAllowedKeys{
        "input_image_h", "input_image_w", "image_mean",      "image_std",
        "num_queries",   "num_classes",   "score_threshold", "top_k",
    };
    for (const auto& [key, _] : json.items()) {
        if (kAllowedKeys.find(key) == kAllowedKeys.end())
            throw std::invalid_argument("Unexpected LW-DETR runtime.json key: " + key);
    }
    PreprocessConfig config;
    config.input_image_h = positive_dimension(json, "input_image_h");
    config.input_image_w = positive_dimension(json, "input_image_w");
    config.image_mean = normalization_channels(json.at("image_mean"));
    config.image_std = normalization_channels(json.at("image_std"));
    validate_preprocess_config(config);
    return config;
}

} // namespace
} // namespace trtmc::lw_detr

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    using namespace trtmc::lw_detr;
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("lw_detr does not support --kv-cache-size");
    const auto data = require_section(context.reader, "runtime.json");
    const auto json = parse_unique_json(data);
    auto config = parse_config(json);
    const auto queries = positive_dimension(json, "num_queries");
    const auto classes = positive_dimension(json, "num_classes");
    const auto score_threshold = parse_threshold(json);
    const auto top_k = positive_dimension(json, "top_k");
    const auto plan = require_section(context.reader, "engine.plan");
    auto engine = context.backend.create_module(plan.data(), plan.size(), {});
    return new Pipeline(std::move(engine), std::move(config), queries, classes, score_threshold,
                        top_k);
}
