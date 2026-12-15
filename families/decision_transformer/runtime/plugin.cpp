/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/decision_transformer/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <nlohmann/json.hpp>
#include <stdexcept>

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    using namespace trtmc::decision_transformer;
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("decision_transformer does not support --kv-cache-size");
    if (context.reader.info().task != "trajectory_to_control_predictions")
        throw std::invalid_argument("decision_transformer bundle task is unsupported");
    const auto raw = context.reader.read_section("runtime.json");
    const auto json = nlohmann::json::parse(raw.begin(), raw.end());
    RuntimeConfig config;
    config.context_length = json.at("context_length").get<int32_t>();
    config.state_dim = json.at("state_dim").get<int32_t>();
    config.action_dim = json.at("action_dim").get<int32_t>();
    config.max_ep_len = json.at("max_ep_len").get<int32_t>();
    const auto plan = context.reader.read_section("engine.plan");
    return new Pipeline(context.backend.create_module(plan.data(), plan.size(), {}), config);
}
