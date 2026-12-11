/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/deimv2/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <nlohmann/json.hpp>
#include <stdexcept>
extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("deimv2 does not support --kv-cache-size");
    if (context.reader.info().task != "image_to_boxes")
        throw std::invalid_argument("deimv2 bundle task is unsupported");
    const auto raw = context.reader.read_section("runtime.json");
    const auto config = nlohmann::json::parse(raw.begin(), raw.end());
    const auto plan = context.reader.read_section("engine.plan");
    return new trtmc::deimv2::Pipeline(context.backend.create_module(plan.data(), plan.size(), {}),
                                       config.at("num_queries").get<int32_t>(),
                                       config.at("num_labels").get<int32_t>());
}
