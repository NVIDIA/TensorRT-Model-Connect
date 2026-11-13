/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/chrono_sdnq/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <nlohmann/json.hpp>
#include <stdexcept>
extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("chrono_sdnq does not support --kv-cache-size");
    if (context.reader.info().task != "images_text_to_image_edit")
        throw std::invalid_argument("chrono_sdnq unsupported task");
    auto raw = context.reader.read_section("runtime.json");
    auto j = nlohmann::json::parse(raw.begin(), raw.end());
    trtmc::chrono_sdnq::RuntimeConfig config;
    config.height = j.at("height");
    config.width = j.at("width");
    config.frames = j.at("frames");
    config.text_tokens = j.at("text_tokens");
    config.eos = j.at("eos_token_id");
    config.pad = j.at("pad_token_id");
    config.image_mean = j.at("image_mean").get<std::vector<float>>();
    config.image_std = j.at("image_std").get<std::vector<float>>();
    const auto& schedules = j.at("schedules");
    config.schedules.resize(schedules.size());
    for (size_t n = 1; n < schedules.size(); ++n) {
        config.schedules[n].time = schedules[n].at("time").get<std::vector<float>>();
        config.schedules[n].sigma = schedules[n].at("sigma").get<std::vector<float>>();
    }
    for (const char* name :
         {"text.plan", "image.plan", "encoder.plan", "denoiser.plan", "decoder.plan"})
        if (!context.reader.find_section(name))
            throw std::invalid_argument("chrono_sdnq missing component");
    auto load = [reader = context.reader, backend = &context.backend](const char* name) {
        auto plan = reader.read_section(name);
        return backend->create_module(plan.data(), plan.size(), {});
    };
    auto tokenizer = context.reader.read_section("tokenizer.json");
    return new trtmc::chrono_sdnq::Pipeline(
        std::move(load),
        trtmc::chrono_sdnq::CreateUnigramTokenizer(tokenizer.data(), tokenizer.size(), true),
        std::move(config));
}
