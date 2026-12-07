/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/sam3_lite_text/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <stdexcept>
extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes)
        throw std::invalid_argument("sam3_lite_text does not support --kv-cache-size");
    auto section = [&](const char* name) {
        const auto* p = context.reader.find_section(name);
        if (!p || !p->length)
            throw std::runtime_error(std::string("sam3_lite_text missing ") + name);
        return context.reader.read_section(name);
    };
    const auto bytes = section("runtime.json");
    const auto j = nlohmann::json::parse(bytes.begin(), bytes.end());
    if (j.at("schema_version") != 1 || j.at("image_size") != 1008 || j.at("text_length") != 32 ||
        j.at("num_queries") != 200 || j.at("hidden_size") != 256 || j.at("mask_size") != 288 ||
        j.at("fpn_shapes") != nlohmann::json({{288, 288}, {144, 144}, {72, 72}}) ||
        j.at("score_threshold") != .3 || j.at("mask_threshold") != .5)
        throw std::invalid_argument("sam3_lite_text unsupported runtime schema");
    const auto tokens = section("tokenizer.json");
    const auto vision = section("vision.plan"), text = section("text.plan"),
               core = section("core.plan");
    auto v = context.backend.create_module(vision.data(), vision.size(), {});
    auto t = context.backend.create_module(text.data(), text.size(), {});
    auto c = context.backend.create_module(core.data(), core.size(), {});
    return new trtmc::sam3_lite_text::Pipeline(
        std::move(v), std::move(t), std::move(c),
        trtmc::sam3_lite_text::Tokenizer(nlohmann::json::parse(tokens.begin(), tokens.end())));
}
