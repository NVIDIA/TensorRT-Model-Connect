/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/audioldm2/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <stdexcept>
extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes)
        throw std::invalid_argument("audioldm2 does not support --kv-cache-size");
    auto section = [&](const char* name) {
        const auto* p = context.reader.find_section(name);
        if (!p || !p->length)
            throw std::runtime_error(std::string("audioldm2 missing ") + name);
        return context.reader.read_section(name);
    };
    auto json = [&](const char* name) {
        const auto data = section(name);
        return nlohmann::json::parse(data.begin(), data.end());
    };
    const auto j = json("runtime.json");
    if (j.at("schema_version") != 1 || j.at("text_capacity") != 64 ||
        j.at("language_capacity") != 80 || j.at("generated_tokens") != 8 ||
        j.at("latent_channels") != 8 || j.at("latent_height") != 64 || j.at("latent_width") != 16 ||
        j.at("sample_rate") != 16000 || j.at("num_samples") != 40960 ||
        j.at("default_steps") != 2 || j.at("default_guidance") != 3.5 ||
        j.at("duration_seconds") != 2.56)
        throw std::runtime_error("audioldm2 invalid runtime profile");
    trtmc::audioldm2::Schedules schedules;
    for (const auto& [name, profile] : j.at("step_profiles").items())
        schedules.emplace(std::stoi(name), profile.get<std::vector<std::array<float, 3>>>());
    trtmc::audioldm2::BpeTokenizer clap(json("clap-tokenizer.json"));
    const auto model = section("t5.model");
    trtmc::audioldm2::T5Tokenizer t5(std::string(model.begin(), model.end()),
                                     json("t5-tokenizer.json"));
    trtmc::audioldm2::Modules modules;
    const char* names[]{"clap.plan", "t5.plan",   "projection.plan", "language.plan",
                        "unet.plan", "step.plan", "vae.plan",        "vocoder.plan"};
    for (int i = 0; i < 8; ++i) {
        const auto bytes = section(names[i]);
        modules[i] = context.backend.create_module(bytes.data(), bytes.size(), {});
    }
    return new trtmc::audioldm2::Pipeline(std::move(modules), std::move(clap), std::move(t5),
                                          std::move(schedules),
                                          j.at("time_exponents").get<std::vector<float>>());
}
