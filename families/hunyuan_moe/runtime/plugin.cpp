/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/hunyuan_moe/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include <stdexcept>
extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes)
        throw std::invalid_argument("hunyuan_moe does not support --kv-cache-size");
    auto json = [&](const std::string& name) {
        const auto bytes = context.reader.read_section(name);
        return nlohmann::json::parse(bytes.begin(), bytes.end());
    };
    const auto c = json("runtime.json");
    if (c.at("schema_version") != 1 || c.at("layers") != 32 || c.at("hidden_size") != 4096 ||
        c.at("capacity") != 72 || c.at("max_prompt_tokens") != 64 || c.at("max_new_tokens") != 8 ||
        c.at("vocab_size") != 128167 || c.at("eos_ids") != nlohmann::json::array({127960, 127967}) ||
        c.at("precision") != "bf16" || c.at("kv_accumulator") != "fp32")
        throw std::runtime_error("hunyuan_moe invalid runtime profile");
    return new trtmc::hunyuan_moe::Pipeline(context.reader, context.backend,
                                          trtmc::hunyuan_moe::BpeTokenizer(json("tokenizer.json")));
}
