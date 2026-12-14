/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/gptj/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <nlohmann/json.hpp>
#include <stdexcept>

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    namespace gptj = trtmc::gptj;
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("gptj does not support --kv-cache-size");
    auto section = [&](const char* name) {
        const auto* found = context.reader.find_section(name);
        if (!found || found->length == 0)
            throw std::runtime_error(std::string("gptj missing section: ") + name);
        return context.reader.read_section(name);
    };
    const auto data = section("runtime.json");
    const auto json = nlohmann::json::parse(data.begin(), data.end());
    auto integer = [&](const char* key) -> std::int32_t {
        const auto& v = json.at(key);
        if (!v.is_number_integer() ||
            (v.is_number_unsigned()
                 ? v.get<std::uint64_t>() > INT32_MAX
                 : (v.get<std::int64_t>() < INT32_MIN || v.get<std::int64_t>() > INT32_MAX)))
            throw std::invalid_argument(std::string("gptj invalid integer field: ") + key);
        return v.get<std::int32_t>();
    };
    if (integer("schema_version") != 1)
        throw std::invalid_argument("gptj unsupported runtime schema");
    gptj::Config config;
    config.primary_task = context.reader.info().task;
    if (config.primary_task != "text_generation" &&
        config.primary_task != trtmc::internal::ITextContinuation::kTask)
        throw std::invalid_argument("gptj requires a text continuation bundle");
    config.vocab_size = integer("vocab_size");
    config.num_layers = integer("num_layers");
    config.kv_width = integer("kv_width");
    config.max_sequence_length = integer("max_sequence_length");
    config.bos_token_id = integer("bos_token_id");
    config.eos_token_id = integer("eos_token_id");
    config.validate();
    const auto plan = section("decoder.plan");
    const auto tokenizer = section("tokenizer.json");
    return new gptj::Pipeline(context.backend.create_module(plan.data(), plan.size(), {}),
                              gptj::CreateBpeTokenizer(tokenizer.data(), tokenizer.size(), true),
                              config);
}
