/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/dinov3/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <utility>

namespace trtmc::dinov3 {
namespace {

std::vector<char> require_section(const BundleReader& bundle, const char* name) {
    const auto* section = bundle.find_section(name);
    if (section == nullptr || section->length == 0)
        throw std::runtime_error("bundle section is missing or empty: " + std::string(name));
    return bundle.read_section(name);
}

std::int32_t dimension(const nlohmann::json& input, const char* key, bool zero = false) {
    const auto& value = input.at(key);
    if (!value.is_number_integer() ||
        (value.is_number_unsigned() && value.get<std::uint64_t>() > INT32_MAX))
        throw std::runtime_error(std::string("invalid DINOv3 dimension: ") + key);
    const auto n = value.get<std::int64_t>();
    if (n < (zero ? 0 : 1) || n > INT32_MAX)
        throw std::runtime_error(std::string("DINOv3 dimension outside int32 range: ") + key);
    return static_cast<std::int32_t>(n);
}

Dinov3FeatureLayout feature_layout(const nlohmann::json& metadata,
                                   const Dinov3PreprocessConfig& config) {
    const auto& architecture = metadata.at("dinov3_architecture");
    if (architecture != "vit" && architecture != "convnext")
        throw std::runtime_error("unsupported DINOv3 feature-token architecture");
    const auto rows = dimension(metadata, "feature_grid_h"),
               cols = dimension(metadata, "feature_grid_w"),
               regs = dimension(metadata, "num_register_tokens", true);
    if (rows > config.input_image_h || cols > config.input_image_w ||
        (architecture == "convnext" && regs))
        throw std::runtime_error("invalid DINOv3 feature grid or register count");
    return {static_cast<std::uint32_t>(rows), static_cast<std::uint32_t>(cols),
            static_cast<std::uint32_t>(regs),
            architecture == "vit" ? internal::ImageFeatureTokenRole::Class
                                  : internal::ImageFeatureTokenRole::GlobalPooled};
}

Dinov3PreprocessConfig parse_config(const nlohmann::json& json) {
    Dinov3PreprocessConfig config;
    config.input_image_h = dimension(json, "input_image_h");
    config.input_image_w = dimension(json, "input_image_w");
    config.image_mean = json.at("image_mean").get<std::vector<float>>();
    config.image_std = json.at("image_std").get<std::vector<float>>();
    if (config.input_image_h <= 0 || config.input_image_w <= 0 || config.image_mean.size() != 3 ||
        config.image_std.size() != 3) {
        throw std::runtime_error("DINOv3 runtime.json does not match its preprocessing contract");
    }
    return config;
}

std::unique_ptr<ITrtModule> load_engine(IBackend& backend, const std::vector<char>& plan) {
    ModuleCreateOptions options{};
    auto engine = backend.create_module(plan.data(), plan.size(), options);
    if (!engine || !engine->ok())
        throw std::runtime_error("DINOv3 engine failed to load");
    return engine;
}

} // namespace
} // namespace trtmc::dinov3

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("dinov3 does not support --kv-cache-size");
    const auto& primary = context.reader.info().task;
    if (primary != "image_features" &&
        primary != trtmc::internal::IImageToTokenAndPooledFeatures::kTask)
        throw std::invalid_argument("DINOv3 requires its image feature Task");
    const auto config_data = trtmc::dinov3::require_section(context.reader, "runtime.json");
    const auto metadata = nlohmann::json::parse(config_data.begin(), config_data.end());
    auto config = trtmc::dinov3::parse_config(metadata);
    std::optional<trtmc::Dinov3FeatureLayout> layout;
    if (primary == trtmc::internal::IImageToTokenAndPooledFeatures::kTask)
        layout = trtmc::dinov3::feature_layout(metadata, config);
    const auto plan = trtmc::dinov3::require_section(context.reader, "engine.plan");
    auto engine = trtmc::dinov3::load_engine(context.backend, plan);
    return new trtmc::Dinov3ImageFeaturePipeline(std::move(engine), std::move(config), "", layout);
}
