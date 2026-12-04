/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/ddpm/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <nlohmann/json.hpp>
#include <stdexcept>

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("ddpm does not support --kv-cache-size");
    auto section = [&](const char* name) {
        const auto* found = context.reader.find_section(name);
        if (!found || found->length == 0)
            throw std::runtime_error(std::string("ddpm missing bundle section: ") + name);
        return context.reader.read_section(name);
    };
    const auto config = section("runtime.json");
    const auto json = nlohmann::json::parse(config.begin(), config.end());
    if (json.at("schema_version").get<int>() != 1)
        throw std::invalid_argument("ddpm unsupported runtime schema");
    auto alphas = json.at("alphas_cumprod").get<std::vector<float>>();
    if (alphas.size() != json.at("num_train_timesteps").get<std::size_t>())
        throw std::invalid_argument("ddpm cumulative alphas do not match training steps");
    const auto plan = section("unet.plan");
    return new trtmc::ddpm::Pipeline(context.backend.create_module(plan.data(), plan.size(), {}),
                                     json.at("image_size"), std::move(alphas));
}
