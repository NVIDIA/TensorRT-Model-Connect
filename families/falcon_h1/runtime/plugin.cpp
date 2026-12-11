/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/falcon_h1/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <nlohmann/json.hpp>
#include <stdexcept>

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    namespace falcon_h1 = trtmc::falcon_h1;
    if (context.reader.info().task != trtmc::internal::ITextContinuation::kTask)
        throw std::invalid_argument("falcon_h1 requires a text_continuation bundle");
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("falcon_h1 does not support --kv-cache-size");
    auto section = [&](const char* name) {
        const auto* found = context.reader.find_section(name);
        if (!found || found->length == 0)
            throw std::runtime_error(std::string("falcon_h1 missing section: ") + name);
        return context.reader.read_section(name);
    };
    const auto data = section("runtime.json");
    const auto json = nlohmann::json::parse(data.begin(), data.end());
    if (json.at("schema_version").get<int>() != 1)
        throw std::invalid_argument("falcon_h1 unsupported runtime schema");
    falcon_h1::Config config;
    config.vocab_size = json.at("vocab_size");
    config.max_sequence_length = json.at("max_sequence_length");
    config.bos_token_id = json.at("bos_token_id");
    if (json.contains("eos_token_ids"))
        config.eos_token_ids = json.at("eos_token_ids").get<std::vector<std::int32_t>>();
    else
        config.eos_token_ids = {json.at("eos_token_id").get<std::int32_t>()};
    for (const auto& state : json.at("states"))
        config.states.push_back({state.at("input"), state.at("output"),
                                 state.at("shape").get<std::vector<std::int64_t>>()});
    const auto plan = section("decoder.plan");
    const auto tokenizer = section("tokenizer.json");
    return new falcon_h1::Pipeline(
        context.backend.create_module(plan.data(), plan.size(), {}),
        falcon_h1::CreateBpeTokenizer(tokenizer.data(), tokenizer.size(), true), config);
}
