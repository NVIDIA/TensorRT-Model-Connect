/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/anima/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <stdexcept>
extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes)
        throw std::invalid_argument("anima does not support --kv-cache-size");
    auto section = [&](const char* name) {
        const auto* p = context.reader.find_section(name);
        if (!p || !p->length)
            throw std::runtime_error(std::string("anima missing ") + name);
        return context.reader.read_section(name);
    };
    auto json = [&](const char* name) {
        const auto data = section(name);
        return nlohmann::json::parse(data.begin(), data.end());
    };
    const auto j = json("runtime.json");
    if (j.at("schema_version") != 1 || j.at("text_capacity") != 64 ||
        j.at("text_hidden_size") != 1024 || j.at("conditioning_length") != 512 ||
        j.at("conditioning_hidden_size") != 1024 || j.at("latent_channels") != 16 ||
        j.at("latent_side") != 8 || j.at("image_size") != 64 || j.at("default_steps") != 4 ||
        j.at("default_guidance") != 4)
        throw std::runtime_error("anima invalid runtime profile");
    trtmc::anima::Schedules schedules;
    for (const auto& [name, profile] : j.at("step_profiles").items())
        schedules.emplace(std::stoi(name), profile.get<std::vector<std::array<float, 2>>>());
    trtmc::anima::BpeTokenizer qwen(json("qwen-tokenizer.json"));
    const auto model = section("t5.model");
    trtmc::anima::T5Tokenizer t5(std::string(model.begin(), model.end()),
                                 json("t5-tokenizer.json"));
    trtmc::anima::Modules modules;
    const char* names[]{"text.plan", "conditioner.plan", "denoiser.plan", "step.plan", "vae.plan"};
    for (int i = 0; i < 5; ++i) {
        const auto bytes = section(names[i]);
        modules[i] = context.backend.create_module(bytes.data(), bytes.size(), {});
    }
    return new trtmc::anima::Pipeline(std::move(modules), std::move(qwen), std::move(t5),
                                      std::move(schedules));
}
