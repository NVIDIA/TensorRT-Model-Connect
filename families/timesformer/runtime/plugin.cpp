/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/timesformer/runtime/bundle_config.h"
#include "families/timesformer/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <stdexcept>

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("timesformer does not support --kv-cache-size");
    const auto* metadata = context.reader.find_section("runtime.json");
    const auto* engine = context.reader.find_section("classifier.plan");
    if (!metadata || metadata->length == 0 || metadata->length > 65536 || !engine ||
        engine->length == 0)
        throw std::invalid_argument("timesformer bundle is missing runtime metadata or engine");
    const auto encoded = context.reader.read_section("runtime.json");
    trtmc::timesformer::validate_bundle_config(
        {reinterpret_cast<const char*>(encoded.data()), encoded.size()});
    const auto plan = context.reader.read_section("classifier.plan");
    return new trtmc::timesformer::Pipeline(
        context.backend.create_module(plan.data(), plan.size(), {}));
}
