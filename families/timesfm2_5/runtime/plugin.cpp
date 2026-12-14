/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/timesfm2_5/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <nlohmann/json.hpp>
#include <stdexcept>

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    namespace timesfm2_5 = trtmc::timesfm2_5;
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("timesfm2_5 does not support --kv-cache-size");
    auto section = [&](const char* name) {
        const auto* found = context.reader.find_section(name);
        if (!found || found->length == 0)
            throw std::runtime_error(std::string("timesfm2_5 missing section: ") + name);
        return context.reader.read_section(name);
    };
    const auto data = section("runtime.json");
    const auto json = nlohmann::json::parse(data.begin(), data.end());
    if (json.at("schema_version").get<int>() != 1)
        throw std::invalid_argument("timesfm2_5 unsupported runtime schema");
    timesfm2_5::Config config;
    config.context_length = json.at("context_length");
    config.horizon_length = json.at("horizon_length");
    const auto plan = section("forecast.plan");
    return new timesfm2_5::Pipeline(context.backend.create_module(plan.data(), plan.size(), {}),
                                    config);
}
