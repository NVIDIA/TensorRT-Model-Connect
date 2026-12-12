/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/granite_speech_plus/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <cmath>
#include <nlohmann/json.hpp>
#include <stdexcept>
extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes)
        throw std::invalid_argument("granite_speech_plus does not support --kv-cache-size");
    auto section = [&](const char* name) {
        const auto* p = context.reader.find_section(name);
        if (!p || !p->length)
            throw std::runtime_error(std::string("granite_speech_plus missing ") + name);
        return context.reader.read_section(name);
    };
    const auto bytes = section("runtime.json");
    const auto j = nlohmann::json::parse(bytes.begin(), bytes.end());
    if (j.at("schema_version") != 1 || j.at("capacity") != 256 || j.at("num_samples") != 66560 ||
        j.at("sample_rate") != 16000 || j.at("audio_frames") != 208 ||
        j.at("audio_features") != 42 || j.at("audio_token_id") != 100352 ||
        j.at("eos_token_id") != 100257 || j.at("vocab_size") != 100353)
        throw std::invalid_argument("granite_speech_plus unsupported runtime schema");
    trtmc::granite_speech_plus::Config c;
    c.hidden_size = j.at("hidden_size");
    c.vocab_size = j.at("vocab_size");
    c.audio_token_id = j.at("audio_token_id");
    c.eos_token_id = j.at("eos_token_id");
    c.tokens = j.at("tokens").get<std::vector<std::vector<std::uint8_t>>>();
    c.prompt_ids = j.at("prompt_ids").get<std::vector<std::int32_t>>();
    const auto front = section("frontend.json");
    const auto f = nlohmann::json::parse(front.begin(), front.end());
    c.mel.window = f.at("window").get<std::vector<float>>();
    c.mel.filters = f.at("mel_filters").get<std::vector<float>>();
    const auto finite = [](float value) { return std::isfinite(value); };
    if (c.mel.window.size() != 400 || c.mel.filters.size() != 80 * 257 ||
        !std::all_of(c.mel.window.begin(), c.mel.window.end(), finite) ||
        !std::all_of(c.mel.filters.begin(), c.mel.filters.end(), finite))
        throw std::invalid_argument("granite_speech_plus invalid frontend coefficients");
    const auto a = section("audio.plan"), t = section("text.plan");
    auto am = context.backend.create_module(a.data(), a.size(), {});
    auto tm = context.backend.create_module(t.data(), t.size(), {});
    return new trtmc::granite_speech_plus::Pipeline(std::move(am), std::move(tm), std::move(c));
}
