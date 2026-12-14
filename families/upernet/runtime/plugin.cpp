/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/upernet/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <nlohmann/json.hpp>
#include <stdexcept>

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("upernet does not support --kv-cache-size");
    const auto data = context.reader.read_section("runtime.json");
    const auto value = nlohmann::json::parse(data);
    trtmc::upernet::Config config;
    config.num_classes = value.at("num_classes");
    config.preprocessing.input_image_h = value.at("height");
    config.preprocessing.input_image_w = value.at("width");
    config.preprocessing.image_mean = value.at("image_mean").get<std::vector<float>>();
    config.preprocessing.image_std = value.at("image_std").get<std::vector<float>>();
    auto plan = context.reader.read_section("engine.plan");
    auto module = context.backend.create_module(plan.data(), plan.size(), {});
    return new trtmc::upernet::Pipeline(std::move(module), std::move(config));
}
