/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/colpali/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <nlohmann/json.hpp>
#include <stdexcept>
extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("colpali does not support --kv-cache-size");
    if (context.reader.info().task != "text_image_to_relevance")
        throw std::invalid_argument("colpali unsupported bundle task");
    const auto raw = context.reader.read_section("runtime.json");
    const auto j = nlohmann::json::parse(raw.begin(), raw.end());
    trtmc::colpali::RuntimeConfig cfg;
    cfg.document_ids = j.at("document_ids").get<std::vector<int32_t>>();
    cfg.query_prefix = j.at("query_prefix");
    cfg.query_suffix = j.at("query_suffix");
    cfg.image_size = j.at("image_size");
    cfg.feature_dim = j.at("feature_dim");
    cfg.hidden_size = j.at("hidden_size");
    cfg.image_tokens = j.at("image_tokens");
    cfg.max_query_length = j.at("max_query_length");
    auto engine = [&](const char* name) {
        const auto p = context.reader.read_section(name);
        return context.backend.create_module(p.data(), p.size(), {});
    };
    const auto t = context.reader.read_section("tokenizer.json");
    return new trtmc::colpali::Pipeline(
        engine("vision.plan"), engine("embedding.plan"),
        trtmc::colpali::CreateBpeTokenizer(t.data(), t.size(), false), std::move(cfg));
}
