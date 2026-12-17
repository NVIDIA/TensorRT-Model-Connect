/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/dia/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <nlohmann/json.hpp>
#include <stdexcept>
extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes)
        throw std::invalid_argument("dia does not support --kv-cache-size");
    auto section = [&](const char* name) {
        const auto* p = context.reader.find_section(name);
        if (!p || !p->length)
            throw std::runtime_error(std::string("dia missing ") + name);
        return context.reader.read_section(name);
    };
    const auto& primary = context.reader.info().task;
    if (primary != "audio_generation" && primary != trtmc::internal::ITextToSpeech::kTask)
        throw std::invalid_argument("dia requires a speech synthesis bundle");
    const auto bytes = section("runtime.json");
    const auto j = nlohmann::json::parse(bytes.begin(), bytes.end());
    if (j.at("schema_version") != 1 || j.at("text_capacity") != 256 ||
        j.at("audio_capacity") != 160 || j.at("channels") != 9 || j.at("vocab_size") != 1028 ||
        j.at("encoder_hidden_size") != 1024 || j.at("sample_rate") != 44100 ||
        j.at("hop_length") != 512 || j.at("max_new_tokens") != 128 ||
        j.at("bos_token_id") != 1026 || j.at("eos_token_id") != 1024 ||
        j.at("pad_token_id") != 1025 ||
        j.at("delay_pattern") != nlohmann::json::array({0, 8, 9, 10, 11, 12, 13, 14, 15}))
        throw std::runtime_error("dia invalid runtime profile");
    const auto encoder = section("encoder.plan"), decoder = section("decoder.plan"),
               codec = section("codec.plan");
    return new trtmc::dia::Pipeline(
        context.backend.create_module(encoder.data(), encoder.size(), {}),
        context.backend.create_module(decoder.data(), decoder.size(), {}),
        context.backend.create_module(codec.data(), codec.size(), {}), primary);
}
