/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/convnextv2/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <cmath>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace trtmc::convnextv2 {
namespace {

// Pillow's filter number for bicubic, the only resize this family reproduces.
constexpr std::int32_t kBicubic = 3;

std::vector<char> require_section(const BundleReader& bundle, const char* name) {
    const auto* section = bundle.find_section(name);
    if (section == nullptr || section->length == 0)
        throw std::runtime_error("bundle section is missing or empty: " + std::string(name));
    return bundle.read_section(name);
}

std::vector<float> triple(const nlohmann::json& json, const char* name, double minimum) {
    const auto& entries = json.at(name);
    if (!entries.is_array() || entries.size() != 3)
        throw std::runtime_error(std::string("convnextv2 runtime.json has invalid ") + name);
    std::vector<float> values;
    for (const auto& entry : entries) {
        if (!entry.is_number())
            throw std::runtime_error(std::string("convnextv2 runtime.json has invalid ") + name);
        const auto value = entry.get<double>();
        if (!std::isfinite(value) || value < minimum || value > 1.0)
            throw std::runtime_error(std::string("convnextv2 runtime.json has invalid ") + name);
        values.push_back(static_cast<float>(value));
    }
    return values;
}

void require_integer(const nlohmann::json& json, const char* name, std::uint32_t expected) {
    const auto& value = json.at(name);
    if (!value.is_number_unsigned() || value.get<std::uint64_t>() != expected)
        throw std::runtime_error(std::string("convnextv2 runtime.json has invalid ") + name);
}

RuntimeConfig parse_config(const std::vector<char>& data) {
    const auto json = nlohmann::json::parse(data.begin(), data.end());
    RuntimeConfig config;
    require_integer(json, "input_image_h", 384);
    require_integer(json, "input_image_w", 384);
    require_integer(json, "resample", kBicubic);
    require_integer(json, "num_classes", 1000);
    config.preprocess.image_mean = triple(json, "image_mean", 0.0);
    config.preprocess.image_std = triple(json, "image_std", 1e-6);
    config.num_classes = 1000;
    config.labels = json.at("labels").get<std::vector<std::string>>();
    config.vocabulary_id = json.at("vocabulary_id").get<std::string>();
    if (config.labels.size() != 1000 ||
        config.vocabulary_id != "facebook/convnextv2-base-22k-384" ||
        std::any_of(config.labels.begin(), config.labels.end(),
                    [](const auto& label) { return label.empty(); }))
        throw std::runtime_error("convnextv2 runtime.json has invalid class metadata");
    return config;
}

std::string require_task(const BundleReader& bundle) {
    const auto& task = bundle.info().task;
    if (task != internal::IImageToClassScores::kTask)
        throw std::runtime_error("convnextv2 bundle declares an unsupported task: " + task);
    return task;
}

} // namespace
} // namespace trtmc::convnextv2

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("convnextv2 does not support --kv-cache-size");
    const auto config_data = trtmc::convnextv2::require_section(context.reader, "runtime.json");
    const auto plan = trtmc::convnextv2::require_section(context.reader, "model.plan");

    auto config = trtmc::convnextv2::parse_config(config_data);
    auto primary_task = trtmc::convnextv2::require_task(context.reader);
    trtmc::ModuleCreateOptions options{};
    auto engine = context.backend.create_module(plan.data(), plan.size(), options);
    if (!engine || !engine->ok())
        throw std::runtime_error("convnextv2 engine failed to load");
    return new trtmc::convnextv2::Pipeline(std::move(engine), std::move(config),
                                           std::move(primary_task));
}
