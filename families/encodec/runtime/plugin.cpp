/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/encodec/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <nlohmann/json.hpp>
#include <stdexcept>

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("encodec does not support --kv-cache-size");
    auto section = [&](const char* name) {
        const auto* found = context.reader.find_section(name);
        if (!found || !found->length)
            throw std::runtime_error(std::string("encodec missing ") + name);
        return context.reader.read_section(name);
    };
    const auto bytes = section("runtime.json");
    const auto json = nlohmann::json::parse(bytes.begin(), bytes.end());
    if (json.at("schema_version") != 1 || json.at("channels") != 1 || json.at("samples") != 6400 ||
        json.at("frames") != 20)
        throw std::invalid_argument("encodec unsupported runtime schema");
    trtmc::encodec::Config config;
    config.sample_rate = json.at("sample_rate");
    config.codebooks = json.at("codebooks");
    config.codebook_size = json.at("codebook_size");
    config.hop = json.at("hop_length");
    config.max_samples = json.at("max_samples");
    config.codec_id = json.at("codec_id");
    const auto encoder = section("encode.plan");
    auto encoder_module = context.backend.create_module(encoder.data(), encoder.size(), {});
    const auto decoder = section("decode.plan");
    auto decoder_module = context.backend.create_module(decoder.data(), decoder.size(), {});
    return new trtmc::encodec::Pipeline(std::move(encoder_module), std::move(decoder_module),
                                        std::move(config));
}
