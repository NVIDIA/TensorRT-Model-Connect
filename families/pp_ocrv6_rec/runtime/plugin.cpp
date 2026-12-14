/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/pp_ocrv6_rec/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <nlohmann/json.hpp>
#include <stdexcept>

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("pp_ocrv6_rec does not support --kv-cache-size");
    if (context.reader.info().task != "images_text_to_text")
        throw std::invalid_argument("pp_ocrv6_rec bundle task is unsupported");
    const auto raw = context.reader.read_section("runtime.json");
    const auto config = nlohmann::json::parse(raw.begin(), raw.end());
    if (config.at("height").get<int>() != 48 || config.at("width").get<int>() != 320)
        throw std::invalid_argument("pp_ocrv6_rec image geometry is unsupported");
    const auto plan = context.reader.read_section("engine.plan");
    return new trtmc::pp_ocrv6_rec::Pipeline(
        context.backend.create_module(plan.data(), plan.size(), {}),
        config.at("sequence_length").get<int32_t>(),
        config.at("characters").get<std::vector<std::string>>());
}
