/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/vits/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <nlohmann/json.hpp>
#include <stdexcept>

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("vits does not support --kv-cache-size");
    if (context.reader.info().task != std::string(trtmc::internal::ITextToSpeech::kTask))
        throw std::invalid_argument("vits supports the text_to_speech Task");
    const auto value = nlohmann::json::parse(context.reader.read_section("runtime.json"));
    if (value.at("schema_version").get<int>() != 1)
        throw std::invalid_argument("vits unsupported runtime schema");
    trtmc::vits::Config config;
    config.token_capacity = value.at("token_capacity");
    config.flow_size = value.at("flow_size");
    config.max_frames = value.at("max_frames");
    config.upsample_factor = value.at("upsample_factor");
    config.sample_rate = value.at("sample_rate");
    auto load = [&](const char* name) {
        const auto plan = context.reader.read_section(name);
        return context.backend.create_module(plan.data(), plan.size(), {});
    };
    auto conditioning = load("conditioning.plan");
    auto synthesis = load("synthesis.plan");
    const auto vocab = nlohmann::json::parse(context.reader.read_section("tokenizer.json"));
    return new trtmc::vits::Pipeline(
        std::move(conditioning), std::move(synthesis),
        trtmc::vits::Tokenizer(vocab.get<std::unordered_map<std::string, std::int32_t>>(),
                               config.token_capacity),
        config);
}
