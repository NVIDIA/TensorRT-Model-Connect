/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/dfine/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <nlohmann/json.hpp>
#include <stdexcept>
extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("dfine does not support --kv-cache-size");
    if (context.reader.info().task != trtmc::internal::IImageToBoxes::kTask)
        throw std::invalid_argument("dfine supports image_to_boxes");
    const auto value = nlohmann::json::parse(context.reader.read_section("runtime.json"));
    if (value.at("schema_version") != 1 || value.at("height") != 640 || value.at("width") != 640)
        throw std::invalid_argument("dfine invalid runtime metadata");
    const auto plan = context.reader.read_section("engine.plan");
    return new trtmc::dfine::Pipeline(context.backend.create_module(plan.data(), plan.size(), {}),
                                      value.at("queries"), value.at("labels"));
}
