/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/zoedepth/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <nlohmann/json.hpp>
#include <stdexcept>

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("zoedepth does not support --kv-cache-size");
    if (context.reader.info().task != "monocular_depth")
        throw std::invalid_argument("zoedepth supports monocular_depth");
    const auto value = nlohmann::json::parse(context.reader.read_section("runtime.json"));
    if (value.at("schema_version") != 1 || value.at("height") != 384 || value.at("width") != 512)
        throw std::invalid_argument("zoedepth unsupported runtime geometry");
    const auto& p = value.at("processor");
    if (p.at("size") != nlohmann::json{{"height", 384}, {"width", 512}} || p.at("do_pad") != true ||
        p.at("do_normalize") != true || p.at("keep_aspect_ratio") != true ||
        p.at("ensure_multiple_of") != 32 || p.at("resample") != 2 ||
        p.at("image_mean") != nlohmann::json::array({0.5, 0.5, 0.5}) ||
        p.at("image_std") != nlohmann::json::array({0.5, 0.5, 0.5}))
        throw std::invalid_argument("zoedepth unsupported runtime preprocessing");
    const auto plan = context.reader.read_section("engine.plan");
    return new trtmc::zoedepth::Pipeline(
        context.backend.create_module(plan.data(), plan.size(), {}));
}
