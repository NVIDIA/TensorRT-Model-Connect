/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/moonshine/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <nlohmann/json.hpp>
#include <stdexcept>

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    namespace moonshine = trtmc::moonshine;
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("moonshine does not support --kv-cache-size");
    auto section = [&](const char* name) {
        const auto* found = context.reader.find_section(name);
        if (!found || found->length == 0)
            throw std::runtime_error(std::string("moonshine missing section: ") + name);
        return context.reader.read_section(name);
    };
    const auto data = section("runtime.json");
    const auto json = nlohmann::json::parse(data.begin(), data.end());
    if (json.at("schema_version").get<int>() != 1)
        throw std::invalid_argument("moonshine unsupported runtime schema");
    moonshine::Config config;
    config.vocab_size = json.at("vocab_size");
    config.num_layers = json.at("num_layers");
    config.hidden_size = json.at("hidden_size");
    config.max_sequence_length = json.at("max_sequence_length");
    config.max_samples = json.at("max_samples");
    config.encoder_frames = json.at("encoder_frames");
    config.sample_rate = json.at("sample_rate");
    config.decoder_start_token_id = json.at("decoder_start_token_id");
    config.eos_token_id = json.at("eos_token_id");
    const auto encoder = section("encoder.plan");
    const auto decoder = section("decoder.plan");
    const auto tokenizer = section("tokenizer.json");
    return new moonshine::Pipeline(
        context.backend.create_module(encoder.data(), encoder.size(), {}),
        context.backend.create_module(decoder.data(), decoder.size(), {}),
        moonshine::CreateBpeTokenizer(tokenizer.data(), tokenizer.size(), false, config.vocab_size),
        config);
}
