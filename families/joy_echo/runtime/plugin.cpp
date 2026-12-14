/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/joy_echo/runtime/pipeline.h"
#include "families/joy_echo/runtime/sampling.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <nlohmann/json.hpp>
#include <stdexcept>
extern "C" bool trtmc_joy_echo_register_rms_norm();

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("joy_echo does not support --kv-cache-size");
    if (context.reader.info().task != "text_to_audio_video")
        throw std::invalid_argument("joy_echo unsupported task");
    auto raw = context.reader.read_section("runtime.json");
    auto config = nlohmann::json::parse(raw.begin(), raw.end());
    if (config.at("height") != 256 || config.at("width") != 256 || config.at("frames") != 9 ||
        config.at("fps") != 25. || config.at("text_tokens") != 1024 ||
        config.at("sample_rate") != 48000 || config.at("audio_channels") != 2 ||
        config.at("audio_samples") != 17280 || config.at("decoder_samples") != 15840 ||
        config.at("sigmas").get<std::vector<float>>() !=
            std::vector<float>(trtmc::joy_echo::kSigmas.begin(), trtmc::joy_echo::kSigmas.end()))
        throw std::invalid_argument("joy_echo requires its complete fixed DMD profile");
    for (const char* name :
         {"text.plan", "denoiser.plan", "video_decoder.plan", "audio_decoder.plan"})
        if (!context.reader.find_section(name))
            throw std::invalid_argument("joy_echo missing component");
    if (!trtmc_joy_echo_register_rms_norm())
        throw std::runtime_error("joy_echo could not register its FP32 RMS normalization");
    auto load = [reader = context.reader, backend = &context.backend](const char* name) {
        auto plan = reader.read_section(name);
        return backend->create_module(plan.data(), plan.size(), {});
    };
    auto tokenizer = context.reader.read_section("tokenizer.json");
    return new trtmc::joy_echo::Pipeline(
        std::move(load),
        trtmc::joy_echo::CreateBpeTokenizer(tokenizer.data(), tokenizer.size(), true));
}
