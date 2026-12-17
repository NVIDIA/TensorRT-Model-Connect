/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/sana/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <nlohmann/json.hpp>
#include <stdexcept>
extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("sana does not support --kv-cache-size");
    if (context.reader.info().task != "text_to_image")
        throw std::invalid_argument("sana bundle task is unsupported");
    const auto raw = context.reader.read_section("runtime.json");
    const auto json = nlohmann::json::parse(raw.begin(), raw.end());
    trtmc::sana::RuntimeConfig config;
    config.context_length = json.at("context_length").get<int32_t>();
    config.encoder_length = json.at("encoder_length").get<int32_t>();
    config.instruction = json.at("instruction").get<std::string>();
    config.pad_token_id = json.at("pad_token_id").get<int32_t>();
    config.bos_token_id = json.at("bos_token_id").get<int32_t>();
    config.scaling_factor = json.at("scaling_factor").get<float>();
    config.timestep_scale = json.at("timestep_scale").get<float>();
    auto engine = [&](const char* name) {
        const auto plan = context.reader.read_section(name);
        return context.backend.create_module(plan.data(), plan.size(), {});
    };
    const auto tokenizer = context.reader.read_section("tokenizer.json");
    return new trtmc::sana::Pipeline(
        engine("text.plan"), engine("denoiser.plan"), engine("decoder.plan"),
        trtmc::sana::CreateBpeTokenizer(tokenizer.data(), tokenizer.size(), true),
        std::move(config));
}
