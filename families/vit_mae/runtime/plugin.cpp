/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/vit_mae/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <nlohmann/json.hpp>
#include <stdexcept>

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    namespace mae = trtmc::vit_mae;
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("vit_mae does not support --kv-cache-size");
    if (context.reader.info().task != "image_to_token_features")
        throw std::invalid_argument("vit_mae requires image_to_token_features");
    auto section = [&](const char* name) {
        const auto* found = context.reader.find_section(name);
        if (!found || found->length == 0)
            throw std::runtime_error(std::string("vit_mae missing section: ") + name);
        return context.reader.read_section(name);
    };
    const auto data = section("runtime.json");
    const auto json = nlohmann::json::parse(data.begin(), data.end());
    const auto& version = json.at("schema_version");
    if (!version.is_number_integer() || version != 1)
        throw std::invalid_argument("vit_mae unsupported runtime schema");
    mae::Config config;
    config.preprocess.input_image_h = config.preprocess.input_image_w = json.at("image_size");
    config.preprocess.image_mean = json.at("image_mean").get<std::vector<float>>();
    config.preprocess.image_std = json.at("image_std").get<std::vector<float>>();
    config.preprocess.resample = static_cast<trtmc::VitMaeResample>(json.at("resample").get<int>());
    config.patch_size = json.at("patch_size");
    config.patches = json.at("patches");
    config.kept = json.at("kept");
    config.hidden_size = json.at("hidden_size");
    trtmc::validate_vit_mae_preprocess(config.preprocess);
    const auto plan = section("model.plan");
    return new mae::Pipeline(context.backend.create_module(plan.data(), plan.size(), {}),
                             std::move(config));
}
