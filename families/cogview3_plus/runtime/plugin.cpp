/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/cogview3_plus/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <nlohmann/json.hpp>
#include <stdexcept>
extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("cogview3_plus does not support --kv-cache-size");
    if (context.reader.info().task != "text_to_image")
        throw std::invalid_argument("cogview3_plus bundle task is unsupported");
    const auto raw = context.reader.read_section("runtime.json");
    const auto j = nlohmann::json::parse(raw.begin(), raw.end());
    trtmc::cogview3_plus::RuntimeConfig config;
    config.height = j.at("height");
    config.width = j.at("width");
    config.latent_channels = j.at("latent_channels");
    config.latent_side = j.at("latent_side");
    config.text_tokens = j.at("text_tokens");
    config.text_width = j.at("text_width");
    config.eos_token_id = j.at("eos_token_id");
    config.pad_token_id = j.at("pad_token_id");
    const auto& schedules = j.at("schedules");
    config.schedules.resize(schedules.size());
    for (size_t count = 1; count < schedules.size(); ++count) {
        const auto time = schedules[count].at("time").get<std::vector<int32_t>>();
        const auto sa = schedules[count].at("root_alpha").get<std::vector<float>>();
        const auto sb = schedules[count].at("root_beta").get<std::vector<float>>();
        const auto a = schedules[count].at("a").get<std::vector<float>>();
        const auto b = schedules[count].at("b").get<std::vector<float>>();
        if (time.size() < count || time.size() > count + 1 || sa.size() != time.size() ||
            sb.size() != time.size() || a.size() != time.size() || b.size() != time.size())
            throw std::invalid_argument("cogview3_plus malformed schedule arrays");
        for (size_t i = 0; i < time.size(); ++i)
            config.schedules[count].push_back({time[i], sa[i], sb[i], a[i], b[i]});
    }
    const auto tokenizer = context.reader.read_section("tokenizer.json");
    auto engine = [&](const char* name) {
        auto plan = context.reader.read_section(name);
        return context.backend.create_module(plan.data(), plan.size(), {});
    };
    return new trtmc::cogview3_plus::Pipeline(
        engine("text.plan"), engine("denoiser.plan"), engine("decoder.plan"),
        trtmc::cogview3_plus::CreateUnigramTokenizer(tokenizer.data(), tokenizer.size(), true),
        std::move(config));
}
