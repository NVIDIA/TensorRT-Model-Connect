/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/xlm_roberta_xl/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    namespace xlm = trtmc::xlm_roberta_xl;
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("xlm_roberta_xl does not support --kv-cache-size");
    auto section = [&](const char* name) {
        const auto* found = context.reader.find_section(name);
        if (!found || found->length == 0)
            throw std::runtime_error(std::string("xlm_roberta_xl missing section: ") + name);
        return context.reader.read_section(name);
    };
    const auto data = section("runtime.json");
    const auto json = nlohmann::json::parse(data.begin(), data.end());
    const auto& version = json.at("schema_version");
    if (!version.is_number_integer() || version != 1)
        throw std::invalid_argument("xlm_roberta_xl unsupported runtime schema");
    const auto& vocab_size = json.at("vocab_size");
    if (!vocab_size.is_number_integer() || vocab_size <= 0 ||
        vocab_size > std::numeric_limits<std::int32_t>::max())
        throw std::invalid_argument("xlm_roberta_xl invalid encoder vocabulary size");
    xlm::Config config;
    config.vocab_size = vocab_size.get<std::int32_t>();
    config.hidden_size = json.at("hidden_size");
    config.max_sequence_length = json.at("max_sequence_length");
    config.pad_token_id = json.at("pad_token_id");
    const auto tokenizer = section("tokenizer.json");
    auto validated =
        xlm::CreateUnigramTokenizer(tokenizer.data(), tokenizer.size(), config.vocab_size, true);
    const auto plan = section("encoder.plan");
    return new xlm::Pipeline(context.backend.create_module(plan.data(), plan.size(), {}),
                             std::move(validated), config);
}
