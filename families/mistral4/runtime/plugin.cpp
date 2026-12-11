/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/mistral4/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <cstring>
#include <nlohmann/json.hpp>
#include <stdexcept>

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("mistral4 does not support --kv-cache-size");
    if (context.reader.info().task != "conditional_text_generation")
        throw std::invalid_argument("mistral4 invalid task");
    const auto raw = context.reader.read_section("runtime.json");
    const auto j = nlohmann::json::parse(raw.begin(), raw.end());
    trtmc::mistral4::RuntimeConfig config;
    config.layers = j.at("layers");
    config.hidden_size = j.at("hidden_size");
    config.vocab_size = j.at("vocab_size");
    config.max_sequence_length = j.at("max_sequence_length");
    config.max_initial_tokens = j.at("max_initial_tokens");
    config.eos_token_id = j.at("eos_token_id");
    config.prefix_ids = j.at("prefix_ids").get<std::vector<int32_t>>();
    config.suffix_ids = j.at("suffix_ids").get<std::vector<int32_t>>();
    config.special_token_ids = j.at("special_token_ids").get<std::vector<int32_t>>();
    config.control_strings = j.at("control_strings").get<std::vector<std::string>>();
    auto weights = [&](const std::string& group) {
        std::vector<trtmc::mistral4::Weight> result;
        for (const auto& entry : j.at("weights").at(group))
            result.push_back({entry.at("input"), entry.at("section"),
                              entry.at("shape").get<std::vector<int64_t>>()});
        return result;
    };
    config.embedding = weights("embedding");
    config.head = weights("head");
    for (int i = 0; i < config.layers; ++i)
        config.layer.push_back(weights("layer" + std::to_string(i)));
    auto table = [&](const char* name) {
        const auto data = context.reader.read_section(name);
        if (data.size() != 64 * 64 * sizeof(float))
            throw std::invalid_argument("mistral4 invalid rotary table");
        std::vector<float> result(64 * 64);
        std::memcpy(result.data(), data.data(), data.size());
        return result;
    };
    auto engine = [&](const char* name) {
        const auto plan = context.reader.read_section(name);
        return context.backend.create_module(plan.data(), plan.size(), {});
    };
    const auto tokenizer = context.reader.read_section("tokenizer.json");
    return new trtmc::mistral4::Pipeline(
        context.reader, engine("embedding.plan"), engine("layer.plan"), engine("head.plan"),
        trtmc::mistral4::CreateBpeTokenizer(tokenizer.data(), tokenizer.size(), false),
        std::move(config), table("cos.f32"), table("sin.f32"));
}
