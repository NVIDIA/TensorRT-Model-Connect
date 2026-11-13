/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/nucleus_image/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <NvInferPlugin.h>
#include <nlohmann/json.hpp>
#include <stdexcept>
extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("nucleus_image does not support --kv-cache-size");
    if (context.reader.info().task != "text_to_image")
        throw std::invalid_argument("nucleus_image bundle task is unsupported");
    if (!initLibNvInferPlugins(nullptr, ""))
        throw std::runtime_error(
            "nucleus_image cannot initialize TensorRT's standard scatter plugin");
    const auto raw = context.reader.read_section("runtime.json");
    const auto j = nlohmann::json::parse(raw.begin(), raw.end());
    trtmc::nucleus_image::RuntimeConfig config;
    config.height = j.at("height");
    config.width = j.at("width");
    config.latent_channels = j.at("latent_channels");
    config.latent_side = j.at("latent_side");
    config.text_tokens = j.at("text_tokens");
    config.text_width = j.at("text_width");
    config.prompt_prefix = j.at("prompt_prefix");
    config.prompt_suffix = j.at("prompt_suffix");
    config.pad_token_id = j.at("pad_token_id");
    const auto& schedules = j.at("schedules");
    config.schedules.resize(schedules.size());
    for (size_t count = 1; count < schedules.size(); ++count) {
        const auto time = schedules[count].at("time").get<std::vector<float>>();
        const auto delta = schedules[count].at("delta").get<std::vector<float>>();
        if (time.size() != count || delta.size() != count)
            throw std::invalid_argument("nucleus_image malformed schedule arrays");
        for (size_t i = 0; i < count; ++i)
            config.schedules[count].push_back({time[i], delta[i]});
    }
    const auto tokenizer = context.reader.read_section("tokenizer.json");
    for (const char* name : {"text.plan", "denoiser.plan", "decoder.plan"})
        if (!context.reader.find_section(name))
            throw std::invalid_argument("nucleus_image bundle is missing a component");
    // BundleReader owns its metadata; the backend lifetime covers task calls.
    auto engine = [reader = context.reader, backend = &context.backend](const char* name) {
        auto plan = reader.read_section(name);
        return backend->create_module(plan.data(), plan.size(), {});
    };
    return new trtmc::nucleus_image::Pipeline(
        std::move(engine),
        trtmc::nucleus_image::CreateBpeTokenizer(tokenizer.data(), tokenizer.size(), false),
        std::move(config));
}
