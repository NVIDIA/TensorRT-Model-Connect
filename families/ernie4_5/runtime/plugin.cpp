/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/ernie4_5/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <nlohmann/json.hpp>
#include <stdexcept>

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    namespace ernie = trtmc::ernie4_5;
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("ernie4_5 does not support --kv-cache-size");
    auto section = [&](const char* name) {
        const auto* found = context.reader.find_section(name);
        if (!found || found->length == 0)
            throw std::runtime_error(std::string("ernie4_5 missing section: ") + name);
        return context.reader.read_section(name);
    };
    const auto data = section("runtime.json");
    const auto json = nlohmann::json::parse(data.begin(), data.end());
    if (json.at("schema_version").get<int>() != 1)
        throw std::invalid_argument("ernie4_5 unsupported runtime schema");
    ernie::Config config;
    config.vocab_size = json.at("vocab_size");
    config.num_layers = json.at("num_layers");
    config.kv_width = json.at("kv_width");
    config.max_sequence_length = json.at("max_sequence_length");
    config.bos_token_id = json.at("bos_token_id");
    config.eos_token_id = json.at("eos_token_id");
    const auto plan = section("decoder.plan");
    const auto tokenizer = section("tokenizer.json");
    return new ernie::Pipeline(context.backend.create_module(plan.data(), plan.size(), {}),
                               ernie::CreateBpeTokenizer(tokenizer.data(), tokenizer.size(), true),
                               config);
}
