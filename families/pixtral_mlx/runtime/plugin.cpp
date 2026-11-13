/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/pixtral_mlx/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <nlohmann/json.hpp>
#include <stdexcept>

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("pixtral_mlx does not support --kv-cache-size");
    if (context.reader.info().task != "images_text_to_text")
        throw std::invalid_argument("pixtral_mlx bundle task is unsupported");
    const auto raw = context.reader.read_section("runtime.json");
    const auto json = nlohmann::json::parse(raw.begin(), raw.end());
    trtmc::pixtral_mlx::RuntimeConfig config;
    config.height = json.at("height");
    config.width = json.at("width");
    config.image_tokens = json.at("image_tokens");
    config.hidden_size = json.at("hidden_size");
    config.vocab_size = json.at("vocab_size");
    config.max_sequence_length = json.at("max_sequence_length");
    config.prompt_prefix = json.at("prompt_prefix");
    config.prompt_suffix = json.at("prompt_suffix");
    config.normalization = json.at("normalization").get<std::vector<std::vector<float>>>();
    config.control_strings = json.at("control_strings").get<std::vector<std::string>>();
    auto engine = [&](const char* name) {
        const auto plan = context.reader.read_section(name);
        return context.backend.create_module(plan.data(), plan.size(), {});
    };
    const auto tokenizer = context.reader.read_section("tokenizer.json");
    return new trtmc::pixtral_mlx::Pipeline(
        engine("vision.plan"), engine("language.plan"),
        trtmc::pixtral_mlx::CreateBpeTokenizer(tokenizer.data(), tokenizer.size(), false),
        std::move(config));
}
