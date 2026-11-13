/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/pe_audio_video/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <stdexcept>
extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes)
        throw std::invalid_argument("pe_audio_video does not support --kv-cache-size");
    auto section = [&](const char* name) {
        const auto* p = context.reader.find_section(name);
        if (!p || !p->length)
            throw std::runtime_error(std::string("pe_audio_video missing ") + name);
        return context.reader.read_section(name);
    };
    const auto bytes = section("runtime.json");
    const auto j = nlohmann::json::parse(bytes.begin(), bytes.end());
    if (j.at("schema_version") != 1 || j.at("sample_rate") != 48000 ||
        j.at("audio_samples") != 96000 || j.at("audio_frames") != 50 || j.at("num_frames") != 2 ||
        j.at("image_size") != 336 || j.at("text_capacity") != 64 || j.at("hidden_size") != 1792 ||
        j.at("dim") != 1024)
        throw std::runtime_error("pe_audio_video invalid runtime profile");
    const auto tokenizer = section("tokenizer.json");
    trtmc::pe_audio_video::Tokenizer tokens(
        nlohmann::json::parse(tokenizer.begin(), tokenizer.end()));
    trtmc::pe_audio_video::Modules modules;
    const char* names[]{"audio.plan", "vision.plan", "video.plan", "fusion.plan", "text.plan"};
    for (int i = 0; i < 5; ++i) {
        const auto plan = section(names[i]);
        modules[i] = context.backend.create_module(plan.data(), plan.size(), {});
    }
    return new trtmc::pe_audio_video::Pipeline(std::move(modules), std::move(tokens));
}
