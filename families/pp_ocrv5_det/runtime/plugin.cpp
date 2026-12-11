/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/pp_ocrv5_det/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <nlohmann/json.hpp>
#include <stdexcept>
extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("pp_ocrv5_det does not support --kv-cache-size");
    if (context.reader.info().task != "image_to_semantic_segmentation")
        throw std::invalid_argument("pp_ocrv5_det bundle task is unsupported");
    const auto raw = context.reader.read_section("runtime.json");
    const auto config = nlohmann::json::parse(raw.begin(), raw.end());
    if (config.at("height").get<int>() != 960 || config.at("width").get<int>() != 960)
        throw std::invalid_argument("pp_ocrv5_det requires the 960x960 profile");
    const auto plan = context.reader.read_section("engine.plan");
    return new trtmc::pp_ocrv5_det::Pipeline(
        context.backend.create_module(plan.data(), plan.size(), {}));
}
