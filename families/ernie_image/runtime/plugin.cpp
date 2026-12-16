/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/ernie_image/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <stdexcept>

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("ernie_image does not support --kv-cache-size");
    auto section = [&](const char* name) {
        const auto* found = context.reader.find_section(name);
        if (!found || found->length == 0)
            throw std::runtime_error(std::string("ernie_image missing ") + name);
        return context.reader.read_section(name);
    };
    const auto bytes = section("runtime.json");
    const auto config = nlohmann::json::parse(bytes.begin(), bytes.end());
    if (config.at("schema_version") != 1 || config.at("capacity") != 128 ||
        config.at("hidden_size") != 32 || config.at("image_size") != 64 ||
        config.at("packed_channels") != 16 || config.at("grid") != 4)
        throw std::invalid_argument("ernie_image unsupported bundle schema or geometry");
    const auto tokenizer = section("tokenizer.json");
    auto module = [&](const char* name) {
        const auto plan = section(name);
        return context.backend.create_module(plan.data(), plan.size(), {});
    };
    auto text = module("text.plan"), dit = module("dit.plan"), decoder = module("decode.plan");
    return new trtmc::ernie_image::Pipeline(
        std::move(text), std::move(dit), std::move(decoder),
        trtmc::ernie_image::Tokenizer(nlohmann::json::parse(tokenizer.begin(), tokenizer.end())));
}
