/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/hyperclovax/runtime/json_integer.h"
#include "families/hyperclovax/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <nlohmann/json.hpp>
#include <stdexcept>

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    namespace hyperclovax = trtmc::hyperclovax;
    const auto& task = context.reader.info().task;
    if (task != trtmc::ITextGeneration::kTask && task != trtmc::internal::ITextContinuation::kTask)
        throw std::invalid_argument("unsupported HyperCLOVAX bundle Task");
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("hyperclovax does not support --kv-cache-size");
    auto section = [&](const char* name) {
        const auto* found = context.reader.find_section(name);
        if (!found || found->length == 0)
            throw std::runtime_error(std::string("hyperclovax missing section: ") + name);
        return context.reader.read_section(name);
    };
    const auto data = section("runtime.json");
    const auto json = nlohmann::json::parse(data.begin(), data.end());
    const auto integer = [&](const char* field) {
        return hyperclovax::checked_i32(json.at(field), field);
    };
    if (integer("schema_version") != 1)
        throw std::invalid_argument("hyperclovax unsupported runtime schema");
    hyperclovax::Config config;
    config.legacy_primary = task == trtmc::ITextGeneration::kTask;
    config.vocab_size = integer("vocab_size");
    config.num_layers = integer("num_layers");
    config.kv_width = integer("kv_width");
    config.max_sequence_length = integer("max_sequence_length");
    config.bos_token_id = integer("bos_token_id");
    config.eos_token_id = integer("eos_token_id");
    const auto& stops = json.at("stop_token_ids");
    if (!stops.is_array())
        throw std::invalid_argument("hyperclovax stop_token_ids must be an array");
    for (const auto& stop : stops)
        config.stop_token_ids.push_back(hyperclovax::checked_i32(stop, "stop_token_ids"));
    const auto plan = section("decoder.plan");
    const auto tokenizer = section("tokenizer.json");
    return new hyperclovax::Pipeline(context.backend.create_module(plan.data(), plan.size(), {}),
                                     hyperclovax::CreateBpeTokenizer(tokenizer.data(),
                                                                     tokenizer.size(), true,
                                                                     config.vocab_size),
                                     config);
}
