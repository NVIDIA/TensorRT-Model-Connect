/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/evolla/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <nlohmann/json.hpp>
#include <stdexcept>

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("evolla does not support --kv-cache-size");
    if (context.reader.info().task != "protein_text_to_text")
        throw std::invalid_argument("evolla unsupported bundle task");
    const auto raw = context.reader.read_section("runtime.json");
    const auto j = nlohmann::json::parse(raw.begin(), raw.end());
    trtmc::evolla::RuntimeConfig config;
    config.protein_tokens = j.at("protein_tokens");
    config.protein_features = j.at("protein_features");
    config.feature_width = j.at("feature_width");
    config.vocab_size = j.at("vocab_size");
    config.max_sequence_length = j.at("max_sequence_length");
    config.max_initial_tokens = j.at("max_initial_tokens");
    config.eos_token_id = j.at("eos_token_id");
    config.protein_vocabulary = j.at("protein_vocabulary").get<std::vector<std::string>>();
    config.prompt_prefix = j.at("prompt_prefix");
    config.prompt_suffix = j.at("prompt_suffix");
    config.control_strings = j.at("control_strings").get<std::vector<std::string>>();
    config.special_token_ids = j.at("special_token_ids").get<std::vector<int32_t>>();
    const auto tokenizer = context.reader.read_section("tokenizer.json");
    auto engine = [&](const char* name) {
        const auto plan = context.reader.read_section(name);
        return context.backend.create_module(plan.data(), plan.size(), {});
    };
    return new trtmc::evolla::Pipeline(
        engine("protein.plan"), engine("language.plan"),
        trtmc::evolla::CreateBpeTokenizer(tokenizer.data(), tokenizer.size(), false),
        std::move(config));
}
