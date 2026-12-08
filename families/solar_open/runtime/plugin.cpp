/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/solar_open/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"

#include <stdexcept>
extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes)
        throw std::invalid_argument("solar_open does not support --kv-cache-size");
    auto json = [&](const std::string& name) {
        const auto bytes = context.reader.read_section(name);
        return nlohmann::json::parse(bytes.begin(), bytes.end());
    };
    const auto c = json("runtime.json");
    if (c.at("schema_version") != 1 || c.at("layers") != 48 || c.at("hidden_size") != 4096 ||
        c.at("capacity") != 72 || c.at("max_prompt_tokens") != 64 || c.at("max_new_tokens") != 8 ||
        c.at("vocab_size") != 196608 || c.at("eos_ids") != nlohmann::json::array({2, 24, 25}) ||
        c.at("precision") != "bf16")
        throw std::runtime_error("solar_open invalid runtime profile");
    return new trtmc::solar_open::Pipeline(context.reader, context.backend,
                                           trtmc::solar_open::BpeTokenizer(json("tokenizer.json")));
}
