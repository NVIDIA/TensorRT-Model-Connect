/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/kandinsky22/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <nlohmann/json.hpp>
#include <stdexcept>

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("kandinsky22 does not support --kv-cache-size");
    if (context.reader.info().task != "embedding_to_image")
        throw std::invalid_argument("kandinsky22 unsupported bundle task");
    const auto raw = context.reader.read_section("runtime.json");
    const auto j = nlohmann::json::parse(raw.begin(), raw.end());
    trtmc::kandinsky22::RuntimeConfig config;
    config.height = j.at("height");
    config.width = j.at("width");
    config.embedding_size = j.at("embedding_size");
    config.latent_side = j.at("latent_side");
    config.latent_channels = j.at("latent_channels");
    const auto& schedules = j.at("schedules");
    config.schedules.resize(schedules.size());
    for (size_t count = 1; count < schedules.size(); ++count)
        for (const auto& step : schedules[count])
            config.schedules[count].push_back({step.at("time"), step.at("alpha_sqrt"),
                                               step.at("beta_sqrt"), step.at("original_coeff"),
                                               step.at("sample_coeff"), step.at("noise_std")});
    auto engine = [&](const char* name) {
        const auto plan = context.reader.read_section(name);
        return context.backend.create_module(plan.data(), plan.size(), {});
    };
    return new trtmc::kandinsky22::Pipeline(engine("denoiser.plan"), engine("decoder.plan"),
                                            std::move(config));
}
