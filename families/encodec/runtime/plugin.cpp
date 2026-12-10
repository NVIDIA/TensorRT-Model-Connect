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
    trtmc::encodec::Config config;
    config.primary_task = context.reader.info().task;
    if (config.primary_task != "audio_codec" &&
        config.primary_task != trtmc::internal::IAudioToCodecTokens::kTask &&
        config.primary_task != trtmc::internal::ICodecTokensToAudio::kTask)
        throw std::invalid_argument("encodec requires an audio codec bundle");
    const auto matches = [&](const char* name, int expected) {
        const auto& field = json.at(name);
        return field.is_number_integer() && field == expected;
    };
    if (!matches("schema_version", 1) || !matches("channels", 1) ||
        !matches("sample_rate", config.sample_rate) || !matches("codebooks", config.codebooks) ||
        !matches("codebook_size", config.codebook_size) || !matches("hop_length", config.hop) ||
        !matches("max_samples", config.max_samples) || !matches("samples", config.max_samples) ||
        !matches("frames", config.max_samples / config.hop))
        throw std::invalid_argument("encodec unsupported runtime geometry");
    config.codec_id = json.at("codec_id");
    if (!config.valid())
        throw std::invalid_argument("encodec invalid codec identity");
    const auto encoder = section("encode.plan");
    auto encoder_module = context.backend.create_module(encoder.data(), encoder.size(), {});
    const auto decoder = section("decode.plan");
    auto decoder_module = context.backend.create_module(decoder.data(), decoder.size(), {});
    return new trtmc::encodec::Pipeline(std::move(encoder_module), std::move(decoder_module),
                                        std::move(config));
}
