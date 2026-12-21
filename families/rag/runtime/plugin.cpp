/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/rag/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <nlohmann/json.hpp>
#include <stdexcept>
extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("rag does not support --kv-cache-size");
    if (context.reader.info().task != "context_question_answering")
        throw std::invalid_argument("rag bundle task is unsupported");
    const auto raw = context.reader.read_section("runtime.json");
    const auto j = nlohmann::json::parse(raw.begin(), raw.end());
    trtmc::rag::RuntimeConfig config;
    config.source_length = j.at("source_length");
    config.hidden_size = j.at("hidden_size");
    config.vocab_size = j.at("vocab_size");
    config.decoder_start_token_id = j.at("decoder_start_token_id");
    config.eos_token_id = j.at("eos_token_id");
    config.pad_token_id = j.at("pad_token_id");
    if (!j.at("forced_bos_token_id").is_null())
        config.forced_bos_token_id = j.at("forced_bos_token_id");
    if (!j.at("forced_eos_token_id").is_null())
        config.forced_eos_token_id = j.at("forced_eos_token_id");
    config.prefix = j.at("prefix");
    config.title_sep = j.at("title_sep");
    config.doc_sep = j.at("doc_sep");
    const auto tokenizer = context.reader.read_section("tokenizer.json");
    auto engine = [&](const char* name) {
        const auto plan = context.reader.read_section(name);
        return context.backend.create_module(plan.data(), plan.size(), {});
    };
    return new trtmc::rag::Pipeline(
        engine("encoder.plan"), engine("decoder.plan"),
        trtmc::rag::CreateBpeTokenizer(tokenizer.data(), tokenizer.size(), true),
        std::move(config));
}
