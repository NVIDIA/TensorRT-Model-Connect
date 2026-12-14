/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/higgs_audio_v2/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <nlohmann/json.hpp>
#include <stdexcept>
extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes)
        throw std::invalid_argument("higgs_audio_v2 does not support --kv-cache-size");
    auto section = [&](const char* name) {
        const auto* p = context.reader.find_section(name);
        if (!p || !p->length)
            throw std::runtime_error(std::string("higgs_audio_v2 missing ") + name);
        return context.reader.read_section(name);
    };
    const auto bytes = section("runtime.json");
    const auto j = nlohmann::json::parse(bytes.begin(), bytes.end());
    if (j.at("schema_version") != 1 || j.at("capacity") != 512 || j.at("channels") != 8 ||
        j.at("vocab_size") != 1026 || j.at("sample_rate") != 24000 || j.at("hop_length") != 960 ||
        j.at("max_new_tokens") != 128 || j.at("audio_token_id") != 128016 ||
        j.at("audio_delay_token_id") != 128014 || j.at("audio_bos_token_id") != 128013 ||
        j.at("audio_stream_bos_id") != 1024 || j.at("audio_stream_eos_id") != 1025)
        throw std::runtime_error("higgs_audio_v2 invalid runtime profile");
    const auto decoder = section("decoder.plan");
    auto decoder_module = context.backend.create_module(decoder.data(), decoder.size(), {});
    const auto codec = section("codec.plan");
    auto codec_module = context.backend.create_module(codec.data(), codec.size(), {});
    const auto model = section("tokenizer.json");
    return new trtmc::higgs_audio_v2::Pipeline(
        std::move(decoder_module), std::move(codec_module),
        trtmc::higgs_audio_v2::Tokenizer(nlohmann::json::parse(model.begin(), model.end())));
}
