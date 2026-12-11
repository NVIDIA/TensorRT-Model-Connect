/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/hunyuan_video/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <stdexcept>
extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes)
        throw std::invalid_argument("hunyuan_video does not support --kv-cache-size");
    auto section = [&](const char* name) {
        const auto* p = context.reader.find_section(name);
        if (!p || !p->length)
            throw std::runtime_error(std::string("hunyuan_video missing ") + name);
        return context.reader.read_section(name);
    };
    auto json = [&](const char* name) {
        const auto data = section(name);
        return nlohmann::json::parse(data.begin(), data.end());
    };
    const auto c = json("runtime.json");
    if (c.at("schema_version") != 1 || c.at("llama_capacity") != 111 || c.at("crop_start") != 95 ||
        c.at("text_capacity") != 16 || c.at("clip_capacity") != 77 ||
        c.at("text_hidden_size") != 4096 || c.at("pooled_hidden_size") != 768 ||
        c.at("latent_channels") != 16 || c.at("latent_frames") != 2 || c.at("latent_side") != 8 ||
        c.at("image_size") != 64 || c.at("num_frames") != 5 || c.at("default_steps") != 2 ||
        c.at("default_guidance") != 6)
        throw std::runtime_error("hunyuan_video invalid runtime profile");
    trtmc::hunyuan_video::Schedules schedules;
    for (const auto& [name, profile] : c.at("step_profiles").items())
        schedules.emplace(std::stoi(name), profile.get<std::vector<std::array<float, 2>>>());
    trtmc::hunyuan_video::BpeTokenizer llama(json("llama-tokenizer.json"));
    trtmc::hunyuan_video::ClipTokenizer clip(json("clip-tokenizer.json"),
                                             json("html-entities.json"));
    trtmc::hunyuan_video::Modules modules;
    const char* names[]{"llama.plan", "clip.plan", "transformer.plan", "step.plan", "vae.plan"};
    for (int i = 0; i < 5; ++i) {
        const auto data = section(names[i]);
        modules[i] = context.backend.create_module(data.data(), data.size(), {});
    }
    return new trtmc::hunyuan_video::Pipeline(std::move(modules), std::move(llama), std::move(clip),
                                              std::move(schedules),
                                              c.at("time_exponents").get<std::vector<float>>(),
                                              c.at("rope_exponents").get<std::vector<float>>());
}
