/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/fun_asr_nano/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <nlohmann/json.hpp>
#include <stdexcept>
extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.reader.info().task != trtmc::internal::ISpeechTranscription::kTask)
        throw std::invalid_argument("fun_asr_nano requires a speech_transcription bundle");
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("fun_asr_nano does not support --kv-cache-size");
    auto section = [&](const char* name) {
        const auto* value = context.reader.find_section(name);
        if (!value || value->length == 0)
            throw std::runtime_error(std::string("fun_asr_nano missing section: ") + name);
        return context.reader.read_section(name);
    };
    const auto raw = section("runtime.json");
    const auto runtime = nlohmann::json::parse(raw.begin(), raw.end());
    if (runtime.at("schema_version").get<int>() != 1 || runtime.at("frames").get<int>() != 67 ||
        runtime.at("capacity").get<int>() != 512 || runtime.at("hidden_size").get<int>() != 1024 ||
        runtime.at("sample_rate").get<int>() != 16000 ||
        runtime.at("min_samples").get<int>() != 400 ||
        runtime.at("max_samples").get<int>() != 64000)
        throw std::invalid_argument("fun_asr_nano unsupported runtime schema or geometry");
    trtmc::fun_asr_nano::Config c;
    c.fbank.window = runtime.at("window").get<std::vector<float>>();
    c.fbank.mel_filters = runtime.at("mel_filters").get<std::vector<float>>();
    const auto encoded = section("tokens.json");
    const auto tokens = nlohmann::json::parse(encoded.begin(), encoded.end());
    if (tokens.at("audio_token_id").get<int>() != 151646 ||
        tokens.at("eos_token_id").get<int>() != 151645)
        throw std::invalid_argument("fun_asr_nano incompatible audio or EOS token");
    c.tokens = tokens.at("tokens").get<std::vector<std::vector<std::uint8_t>>>();
    c.prefixes =
        tokens.at("prefixes").get<std::unordered_map<std::string, std::vector<std::int32_t>>>();
    c.suffix = tokens.at("suffix").get<std::vector<std::int32_t>>();
    const auto audio = section("audio.plan"), text = section("text.plan");
    return new trtmc::fun_asr_nano::Pipeline(
        context.backend.create_module(audio.data(), audio.size(), {}),
        context.backend.create_module(text.data(), text.size(), {}), std::move(c));
}
