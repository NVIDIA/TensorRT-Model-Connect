/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/kosmos2/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <nlohmann/json.hpp>
#include <stdexcept>
extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("kosmos2 does not support --kv-cache-size");
    if (context.reader.info().task != "vision_language_generation")
        throw std::invalid_argument("kosmos2 supports vision_language_generation");
    const auto value = nlohmann::json::parse(context.reader.read_section("runtime.json"));
    if (value.at("schema_version") != 1)
        throw std::invalid_argument("kosmos2 unsupported runtime schema");
    trtmc::kosmos2::Config config;
    config.capacity = value.at("capacity");
    config.latent_queries = value.at("latent_queries");
    config.hidden_size = value.at("hidden_size");
    config.vocab_size = value.at("vocab_size");
    const auto& processor = value.at("processor");
    if (processor.at("use_square_size") != true || processor.at("resample") != 3 ||
        processor.at("size") != nlohmann::json{{"shortest_edge", 224}} ||
        processor.at("crop_size") != nlohmann::json{{"height", 224}, {"width", 224}} ||
        processor.at("do_resize") != true || processor.at("do_normalize") != true ||
        processor.at("do_rescale") != true)
        throw std::invalid_argument("kosmos2 unsupported runtime image preprocessing");
    const auto text = [&](const char* name) {
        const auto data = context.reader.read_section(name);
        return std::string(data.begin(), data.end());
    };
    auto description = nlohmann::json::parse(context.reader.read_section("tokenizer.json"));
    trtmc::kosmos2::Tokenizer tokenizer(text("normalizer.model"), text("tokenizer.model"),
                                        description, config.capacity, config.latent_queries);
    const auto load = [&](const char* name) {
        const auto plan = context.reader.read_section(name);
        return context.backend.create_module(plan.data(), plan.size(), {});
    };
    auto vision = load("vision.plan");
    auto decoder = load("text.plan");
    return new trtmc::kosmos2::Pipeline(std::move(vision), std::move(decoder), std::move(tokenizer),
                                        config);
}
