/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/llada2_moe/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <stdexcept>
extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    const auto& task = context.reader.info().task;
    if (task != trtmc::ITextGeneration::kTask && task != trtmc::internal::ITextContinuation::kTask)
        throw std::invalid_argument("llada2_moe requires a text continuation bundle");
    if (context.kv_cache_size_bytes)
        throw std::invalid_argument("llada2_moe does not support --kv-cache-size");
    auto section = [&](const std::string& name) {
        const auto* p = context.reader.find_section(name);
        if (!p || !p->length)
            throw std::runtime_error("llada2_moe missing " + name);
        return context.reader.read_section(name);
    };
    auto json = [&](const std::string& name) {
        const auto data = section(name);
        return nlohmann::json::parse(data.begin(), data.end());
    };
    const auto c = json("runtime.json");
    if (c.at("schema_version") != 1 || c.at("capacity") != 160 || c.at("hidden_size") != 2048 ||
        c.at("layers") != 20 || c.at("vocab_size") != 157184 || c.at("max_prompt_tokens") != 32 ||
        c.at("max_new_tokens") != 128 || c.at("block_length") != 8 || c.at("eos_id") != 156892 ||
        c.at("mask_id") != 156895 || c.at("quality_threshold") != .7 ||
        c.at("editing_threshold") != .5 || c.at("max_post_steps") != 16)
        throw std::runtime_error("llada2_moe invalid runtime profile");
    trtmc::llada2_moe::Modules modules;
    auto load = [&](const std::string& name) {
        const auto bytes = section(name);
        modules.push_back(context.backend.create_module(bytes.data(), bytes.size(), {}));
    };
    load("embedding.plan");
    load("decoder.plan");
    load("head.plan");
    return new trtmc::llada2_moe::Pipeline(
        std::move(modules), trtmc::llada2_moe::BpeTokenizer(json("tokenizer.json")), task);
}
