/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/colqwen2/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <stdexcept>
extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes)
        throw std::invalid_argument("colqwen2 does not support --kv-cache-size");
    auto section = [&](const char* name) {
        const auto* p = context.reader.find_section(name);
        if (!p || !p->length)
            throw std::runtime_error(std::string("colqwen2 missing ") + name);
        return context.reader.read_section(name);
    };
    const auto bytes = section("runtime.json");
    const auto j = nlohmann::json::parse(bytes.begin(), bytes.end());
    if (j.at("schema_version") != 1 || j.at("capacity") != 128 || j.at("image_size") != 224 ||
        j.at("embedding_dim") != 128 || j.at("image_token_id") != 151655 ||
        j.at("image_tokens") != 64)
        throw std::invalid_argument("colqwen2 unsupported runtime profile");
    trtmc::colqwen2::Config c;
    c.primary_task = context.reader.info().task;
    if (c.primary_task != "multi_vector_retrieval" &&
        c.primary_task != trtmc::internal::ITextToTokenFeatures::kTask &&
        c.primary_task != trtmc::internal::IImageToRetrievalVectors::kTask)
        throw std::invalid_argument("colqwen2 requires a retrieval Task");
    const auto& hidden = j.at("hidden_size");
    if (!hidden.is_number_integer() || hidden <= 0 || hidden > INT32_MAX)
        throw std::invalid_argument("colqwen2 requires a positive int32 hidden size");
    c.hidden_size = hidden.get<int>();
    c.mean = j.at("mean").get<std::vector<float>>();
    c.standard_deviation = j.at("std").get<std::vector<float>>();
    const auto tokenizer = section("tokenizer.json"), vision = section("vision.plan"),
               text = section("text.plan");
    auto v = context.backend.create_module(vision.data(), vision.size(), {});
    auto t = context.backend.create_module(text.data(), text.size(), {});
    return new trtmc::colqwen2::Pipeline(
        std::move(v), std::move(t),
        trtmc::colqwen2::Tokenizer(nlohmann::json::parse(tokenizer.begin(), tokenizer.end())), c);
}
