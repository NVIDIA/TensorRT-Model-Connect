/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/roberta_prelayernorm/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>

namespace {
std::vector<char> section(const trtmc::BundleReader& reader, const char* name) {
    const auto* found = reader.find_section(name);
    if (found == nullptr || found->length == 0)
        throw std::runtime_error("missing roberta_prelayernorm section: " + std::string(name));
    return reader.read_section(name);
}
} // namespace

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    using namespace trtmc::roberta_prelayernorm;
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("roberta_prelayernorm does not support --kv-cache-size");
    if (context.reader.info().task != "masked_text_to_token_scores")
        throw std::invalid_argument("roberta_prelayernorm bundle task is unsupported");
    const auto raw = section(context.reader, "runtime.json");
    const auto json = nlohmann::json::parse(raw.begin(), raw.end());
    RuntimeConfig config;
    config.sequence_length = json.at("max_sequence_length").get<std::int32_t>();
    config.vocab_size = json.at("vocab_size").get<std::int32_t>();
    config.pad_token_id = json.at("pad_token_id").get<std::int32_t>();
    config.bos_token_id = json.at("bos_token_id").get<std::int32_t>();
    config.eos_token_id = json.at("eos_token_id").get<std::int32_t>();
    config.mask_token_id = json.at("mask_token_id").get<std::int32_t>();
    config.vocabulary_id = json.at("vocabulary_id").get<std::string>();
    const auto tokenizer = section(context.reader, "tokenizer.json");
    const auto plan = section(context.reader, "model.plan");
    return new Pipeline(context.backend.create_module(plan.data(), plan.size(), {}),
                        CreateBpeTokenizer(tokenizer.data(), tokenizer.size(), false), config);
}
