/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/seamless_m4t/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <nlohmann/json.hpp>
#include <stdexcept>
extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes)
        throw std::invalid_argument("seamless_m4t does not support --kv-cache-size");
    auto section = [&](const char* name) {
        const auto* info = context.reader.find_section(name);
        if (!info || !info->length)
            throw std::runtime_error(std::string("seamless_m4t missing ") + name);
        return context.reader.read_section(name);
    };
    const auto bytes = section("runtime.json");
    const auto json = nlohmann::json::parse(bytes.begin(), bytes.end());
    if (json.at("schema_version") != 1 || json.at("capacity") != 256 ||
        json.at("hidden_size") != 1024 || json.at("vocab_size") != 256206 ||
        json.at("pad_token_id") != 0 || json.at("eos_token_id") != 3 ||
        json.at("decoder_start_token_id") != 3 || json.at("source_language_token_id") != 256047 ||
        json.at("target_language_token_id") != 256057)
        throw std::invalid_argument("seamless_m4t invalid runtime profile");
    trtmc::seamless_m4t::Config config;
    config.source_ids = json.at("source_language_ids").get<std::vector<std::int32_t>>();
    config.target_ids = json.at("target_language_ids").get<std::vector<std::int32_t>>();
    const auto model = section("tokenizer.model"), description = section("tokenizer.json");
    const auto encoder = section("encoder.plan");
    auto encoder_module = context.backend.create_module(encoder.data(), encoder.size(), {});
    const auto decoder = section("decoder.plan");
    auto decoder_module = context.backend.create_module(decoder.data(), decoder.size(), {});
    return new trtmc::seamless_m4t::Pipeline(
        std::move(encoder_module), std::move(decoder_module),
        trtmc::seamless_m4t::Tokenizer(
            std::string(model.begin(), model.end()),
            nlohmann::json::parse(description.begin(), description.end())),
        config);
}
