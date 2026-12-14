/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/longcat_audio_dit/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <nlohmann/json.hpp>
#include <stdexcept>
extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("longcat_audio_dit does not support --kv-cache-size");
    if (context.reader.info().task != "text_to_audio")
        throw std::invalid_argument("longcat_audio_dit bundle task is unsupported");
    const auto raw = context.reader.read_section("runtime.json");
    const auto j = nlohmann::json::parse(raw.begin(), raw.end());
    trtmc::longcat_audio_dit::RuntimeConfig config;
    config.latent_frames = j.at("latent_frames").get<int32_t>();
    config.latent_dim = j.at("latent_dim").get<int32_t>();
    config.sample_rate = j.at("sample_rate").get<int32_t>();
    config.output_samples = j.at("output_samples").get<int32_t>();
    config.max_text_length = j.at("max_text_length").get<int32_t>();
    config.eos_token_id = j.at("eos_token_id").get<int32_t>();
    const auto& schedules = j.at("schedules");
    config.schedules.resize(schedules.size());
    for (size_t i = 1; i < schedules.size(); ++i) {
        config.schedules[i].time = schedules[i].at("time").get<std::vector<float>>();
        config.schedules[i].delta = schedules[i].at("delta").get<std::vector<float>>();
    }
    auto engine = [&](const char* name) {
        const auto plan = context.reader.read_section(name);
        return context.backend.create_module(plan.data(), plan.size(), {});
    };
    const auto tokenizer = context.reader.read_section("tokenizer.json");
    return new trtmc::longcat_audio_dit::Pipeline(
        engine("text.plan"), engine("denoiser.plan"), engine("decoder.plan"),
        trtmc::longcat_audio_dit::CreateUnigramTokenizer(tokenizer.data(), tokenizer.size(), true),
        std::move(config));
}
