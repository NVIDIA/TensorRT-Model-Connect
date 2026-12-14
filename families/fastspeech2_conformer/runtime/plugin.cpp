/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/fastspeech2_conformer/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <nlohmann/json.hpp>
#include <stdexcept>
extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("fastspeech2_conformer does not support --kv-cache-size");
    if (context.reader.info().task != "text_to_speech")
        throw std::invalid_argument("fastspeech2_conformer unsupported bundle task");
    auto raw = context.reader.read_section("runtime.json");
    auto j = nlohmann::json::parse(raw.begin(), raw.end());
    trtmc::fastspeech2_conformer::RuntimeConfig config;
    config.lexicon = j.at("lexicon").get<decltype(config.lexicon)>();
    config.punctuation = j.at("punctuation").get<decltype(config.punctuation)>();
    config.eos_token_id = j.at("eos_token_id");
    config.max_tokens = j.at("max_tokens");
    config.max_frames = j.at("max_frames");
    config.sample_rate = j.at("sample_rate");
    auto engine = [&](const char* name) {
        auto plan = context.reader.read_section(name);
        return context.backend.create_module(plan.data(), plan.size(), {});
    };
    return new trtmc::fastspeech2_conformer::Pipeline(
        engine("acoustic.plan"), engine("decoder.plan"), engine("vocoder.plan"), std::move(config));
}
