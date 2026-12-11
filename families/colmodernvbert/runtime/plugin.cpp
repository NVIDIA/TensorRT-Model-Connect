/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/colmodernvbert/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <nlohmann/json.hpp>
#include <stdexcept>
extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("colmodernvbert does not support --kv-cache-size");
    if (context.reader.info().task != "text_image_to_relevance")
        throw std::invalid_argument("colmodernvbert unsupported bundle task");
    const auto raw = context.reader.read_section("runtime.json");
    const auto j = nlohmann::json::parse(raw.begin(), raw.end());
    trtmc::colmodernvbert::RuntimeConfig config;
    config.document_tokens = j.at("document_tokens");
    config.max_query_length = j.at("max_query_length");
    config.query_prefix = j.at("query_prefix");
    config.query_suffix = j.at("query_suffix");
    const auto tokenizer = context.reader.read_section("tokenizer.json");
    auto engine = [&](const char* name) {
        auto plan = context.reader.read_section(name);
        return context.backend.create_module(plan.data(), plan.size(), {});
    };
    return new trtmc::colmodernvbert::Pipeline(
        engine("image.plan"), engine("query.plan"),
        trtmc::colmodernvbert::CreateBpeTokenizer(tokenizer.data(), tokenizer.size(), true),
        std::move(config));
}
