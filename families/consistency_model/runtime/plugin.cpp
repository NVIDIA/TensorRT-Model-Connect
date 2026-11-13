/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/consistency_model/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <nlohmann/json.hpp>
#include <stdexcept>
extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("consistency_model does not support --kv-cache-size");
    if (context.reader.info().task != "class_id_to_image")
        throw std::invalid_argument("consistency_model bundle task is unsupported");
    const auto raw = context.reader.read_section("runtime.json");
    const auto j = nlohmann::json::parse(raw.begin(), raw.end());
    if (j.at("height") != 64 || j.at("width") != 64 || j.at("classes") != 1000 ||
        j.at("latent_elements") != 3 * 64 * 64)
        throw std::invalid_argument("consistency_model bundle geometry is unsupported");
    const auto plan = context.reader.read_section("model.plan");
    return new trtmc::consistency_model::Pipeline(
        context.backend.create_module(plan.data(), plan.size(), {}));
}
