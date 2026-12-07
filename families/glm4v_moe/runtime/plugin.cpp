/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/glm4v_moe/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"

#include <stdexcept>
extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes)
        throw std::invalid_argument("glm4v_moe does not support --kv-cache-size");
    auto json = [&](const std::string& name) {
        const auto bytes = context.reader.read_section(name);
        return nlohmann::json::parse(bytes.begin(), bytes.end());
    };
    const auto c = json("runtime.json");
    if (c.at("schema_version") != 1 || c.at("precision") != "bf16" || c.at("layers") != 46 ||
        c.at("hidden_size") != 4096 || c.at("vocab_size") != 151552 || c.at("image_size") != 224 ||
        c.at("image_latents") != 64 || c.at("capacity") != 128 || c.at("max_new_tokens") != 8 ||
        c.at("eos_token_ids") != nlohmann::json::array({151329, 151336, 151338}))
        throw std::runtime_error("glm4v_moe invalid runtime profile");
    return new trtmc::glm4v_moe::Pipeline(context.reader, context.backend,
                                          trtmc::glm4v_moe::Tokenizer(json("tokenizer.json")));
}
