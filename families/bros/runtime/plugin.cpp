/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/bros/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <nlohmann/json.hpp>
#include <stdexcept>
extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("bros does not support --kv-cache-size");
    if (context.reader.info().task !=
        trtmc::internal::IDocumentTokensToTokenAndPooledFeatures::kTask)
        throw std::invalid_argument(
            "bros requires a document_tokens_to_token_and_pooled_features bundle");
    auto section = [&](const char* name) {
        const auto* value = context.reader.find_section(name);
        if (!value || value->length == 0)
            throw std::runtime_error(std::string("bros missing section: ") + name);
        return context.reader.read_section(name);
    };
    const auto data = section("runtime.json");
    const auto json = nlohmann::json::parse(data.begin(), data.end());
    if (json.at("schema_version").get<int>() != 1)
        throw std::invalid_argument("bros unsupported runtime schema");
    trtmc::bros::Config c;
    c.capacity = json.at("capacity");
    c.hidden = json.at("hidden_size");
    c.vocab = json.at("vocab_size");
    c.types = json.at("type_vocab_size");
    c.pad = json.at("pad_token_id");
    const auto plan = section("encoder.plan");
    return new trtmc::bros::Pipeline(context.backend.create_module(plan.data(), plan.size(), {}),
                                     c);
}
