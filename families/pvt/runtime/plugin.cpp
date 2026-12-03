/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/pvt/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <nlohmann/json.hpp>
#include <stdexcept>

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("pvt does not support --kv-cache-size");
    auto section = [&](const char* name) {
        const auto* found = context.reader.find_section(name);
        if (!found || found->length == 0)
            throw std::runtime_error(std::string("pvt missing section: ") + name);
        return context.reader.read_section(name);
    };
    const auto data = section("runtime.json");
    const auto json = nlohmann::json::parse(data.begin(), data.end());
    if (json.at("schema_version").get<int>() != 1)
        throw std::invalid_argument("pvt unsupported runtime schema");
    trtmc::PvtPreprocessConfig preprocess;
    preprocess.input_image_h = preprocess.input_image_w = json.at("image_size");
    preprocess.resample = static_cast<trtmc::PvtResample>(json.at("resample").get<std::int32_t>());
    preprocess.image_mean = json.at("image_mean").get<std::vector<float>>();
    preprocess.image_std = json.at("image_std").get<std::vector<float>>();
    const auto plan = section("classifier.plan");
    return new trtmc::pvt::Pipeline(context.backend.create_module(plan.data(), plan.size(), {}),
                                    std::move(preprocess), json.at("num_classes"));
}
