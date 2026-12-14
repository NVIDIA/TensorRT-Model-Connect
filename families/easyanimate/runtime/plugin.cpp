/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/easyanimate/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <nlohmann/json.hpp>
#include <stdexcept>
extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("easyanimate does not support --kv-cache-size");
    if (context.reader.info().task != "text_to_video")
        throw std::invalid_argument("easyanimate bundle task is unsupported");
    const auto raw = context.reader.read_section("runtime.json");
    const auto j = nlohmann::json::parse(raw.begin(), raw.end());
    trtmc::easyanimate::RuntimeConfig config;
    config.height = j.at("height");
    config.width = j.at("width");
    config.latent_channels = j.at("latent_channels");
    config.latent_side = j.at("latent_side");
    config.text_tokens = j.at("text_tokens");
    config.text_width = j.at("text_width");
    config.prompt_prefix = j.at("prompt_prefix");
    config.prompt_suffix = j.at("prompt_suffix");
    const auto& padding = j.at("pad_token_id");
    if (!padding.is_number_integer())
        throw std::invalid_argument("easyanimate pad_token_id must be an integer");
    const auto padding_id = padding.get<std::int64_t>();
    if (padding_id < 0 || padding_id >= 152064)
        throw std::invalid_argument("easyanimate pad_token_id is outside the text vocabulary");
    config.pad_token_id = static_cast<int>(padding_id);
    const auto& schedules = j.at("schedules");
    config.schedules.resize(schedules.size());
    for (size_t count = 1; count < schedules.size(); ++count) {
        const auto time = schedules[count].at("time").get<std::vector<float>>();
        const auto delta = schedules[count].at("delta").get<std::vector<float>>();
        if (time.size() != count || delta.size() != count)
            throw std::invalid_argument("easyanimate malformed schedule arrays");
        for (size_t i = 0; i < count; ++i)
            config.schedules[count].push_back({time[i], delta[i]});
    }
    const auto tokenizer = context.reader.read_section("tokenizer.json");
    auto engine = [&](const char* name) {
        auto plan = context.reader.read_section(name);
        return context.backend.create_module(plan.data(), plan.size(), {});
    };
    return new trtmc::easyanimate::Pipeline(
        engine("text.plan"), engine("denoiser.plan"), engine("decoder.plan"),
        trtmc::easyanimate::CreateBpeTokenizer(tokenizer.data(), tokenizer.size(), false),
        std::move(config));
}
