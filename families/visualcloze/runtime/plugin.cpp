/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/visualcloze/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <nlohmann/json.hpp>
#include <stdexcept>
extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("visualcloze does not support --kv-cache-size");
    if (context.reader.info().task != "images_text_to_image_edit")
        throw std::invalid_argument("visualcloze unsupported task");
    auto raw = context.reader.read_section("runtime.json");
    auto j = nlohmann::json::parse(raw.begin(), raw.end());
    trtmc::visualcloze::RuntimeConfig config;
    config.height = j.at("height");
    config.width = j.at("width");
    config.text_tokens = j.at("text_tokens");
    config.clip_eos = j.at("clip_eos_token_id");
    config.clip_pad = j.at("clip_pad_token_id");
    config.eos = j.at("eos_token_id");
    config.pad = j.at("pad_token_id");
    config.vae_scale = j.at("vae_scale");
    config.vae_shift = j.at("vae_shift");
    const auto& schedules = j.at("schedules");
    config.schedules.resize(schedules.size());
    for (size_t n = 1; n < schedules.size(); ++n) {
        auto time = schedules[n].at("time").get<std::vector<float>>();
        auto delta = schedules[n].at("delta").get<std::vector<float>>();
        if (time.size() != n || delta.size() != n)
            throw std::invalid_argument("visualcloze malformed schedule arrays");
        for (size_t i = 0; i < n; ++i)
            config.schedules[n].push_back({time[i], delta[i]});
    }
    for (const char* name :
         {"clip.plan", "text.plan", "encoder.plan", "denoiser.plan", "decoder.plan"})
        if (!context.reader.find_section(name))
            throw std::invalid_argument("visualcloze missing component");
    auto load = [reader = context.reader, backend = &context.backend](const char* name) {
        auto plan = reader.read_section(name);
        return backend->create_module(plan.data(), plan.size(), {});
    };
    auto clip = context.reader.read_section("clip_tokenizer.json"),
         text = context.reader.read_section("tokenizer.json");
    return new trtmc::visualcloze::Pipeline(
        std::move(load), trtmc::visualcloze::CreateBpeTokenizer(clip.data(), clip.size(), true),
        trtmc::visualcloze::CreateUnigramTokenizer(text.data(), text.size(), true),
        std::move(config));
}
