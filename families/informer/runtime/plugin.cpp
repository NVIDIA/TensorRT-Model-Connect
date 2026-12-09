/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/informer/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <nlohmann/json.hpp>
#include <stdexcept>
extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.reader.info().task != trtmc::internal::ISeriesAndCovariatesToPointForecast::kTask)
        throw std::invalid_argument(
            "informer requires a series_and_covariates_to_point_forecast bundle");
    if (context.kv_cache_size_bytes)
        throw std::invalid_argument("informer does not support --kv-cache-size");
    auto section = [&](const std::string& name) {
        const auto* value = context.reader.find_section(name);
        if (!value || !value->length)
            throw std::runtime_error("informer missing " + name);
        return context.reader.read_section(name);
    };
    const auto bytes = section("runtime.json");
    const auto profile = nlohmann::json::parse(bytes.begin(), bytes.end());
    if (profile != nlohmann::json{{"schema_version", 1},
                                  {"past_length", 61},
                                  {"prediction_length", 24},
                                  {"time_features", 2},
                                  {"hidden_size", 32},
                                  {"memory_length", 3},
                                  {"feature_size", 6},
                                  {"category_count", 366},
                                  {"attention_seed", 0},
                                  {"forecast_policy", "autoregressive_conditional_mean"}})
        throw std::invalid_argument("informer invalid runtime profile");
    const auto plan = section("encoder.plan");
    auto encoder = context.backend.create_module(plan.data(), plan.size(), {});
    std::vector<std::unique_ptr<trtmc::ITrtModule>> decoders;
    for (int i = 1; i <= 24; ++i) {
        const auto plan = section("decoder_" + std::to_string(i) + ".plan");
        decoders.push_back(context.backend.create_module(plan.data(), plan.size(), {}));
    }
    return new trtmc::informer::Pipeline(std::move(encoder), std::move(decoders));
}
