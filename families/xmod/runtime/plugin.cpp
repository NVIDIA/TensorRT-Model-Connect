/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/xmod/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <nlohmann/json.hpp>
#include <stdexcept>

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    namespace xlm = trtmc::xmod;
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("xmod does not support --kv-cache-size");
    auto section = [&](const char* name) {
        const auto* found = context.reader.find_section(name);
        if (!found || found->length == 0)
            throw std::runtime_error(std::string("xmod missing section: ") + name);
        return context.reader.read_section(name);
    };
    const auto data = section("runtime.json");
    const auto json = nlohmann::json::parse(data.begin(), data.end());
    if (json.at("schema_version").get<int>() != 1)
        throw std::invalid_argument("xmod unsupported runtime schema");
    if (json.at("adapter_language").get<std::string>() != "en_XX")
        throw std::invalid_argument("xmod requires its English adapter profile");
    xlm::Config config;
    config.vocab_size = json.at("vocab_size");
    config.hidden_size = json.at("hidden_size");
    config.max_sequence_length = json.at("max_sequence_length");
    config.pad_token_id = json.at("pad_token_id");
    const auto plan = section("encoder.plan");
    const auto tokenizer = section("tokenizer.json");
    return new xlm::Pipeline(context.backend.create_module(plan.data(), plan.size(), {}),
                             xlm::CreateUnigramTokenizer(tokenizer.data(), tokenizer.size(), true),
                             config);
}
