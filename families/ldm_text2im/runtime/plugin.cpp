/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/ldm_text2im/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <nlohmann/json.hpp>
#include <stdexcept>

namespace {
std::vector<char> section(const trtmc::BundleReader& reader, const char* name) {
    const auto* found = reader.find_section(name);
    if (!found || found->length == 0)
        throw std::runtime_error("ldm_text2im bundle is missing section: " + std::string(name));
    return reader.read_section(name);
}
} // namespace

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    using namespace trtmc::ldm_text2im;
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("ldm_text2im does not support --kv-cache-size");
    if (context.reader.info().task != "text_to_image")
        throw std::invalid_argument("ldm_text2im bundle task is unsupported");
    const auto raw = section(context.reader, "runtime.json");
    const auto json = nlohmann::json::parse(raw.begin(), raw.end());
    RuntimeConfig config;
    config.context_length = json.at("context_length").get<std::int32_t>();
    config.context_width = json.at("context_width").get<std::int32_t>();
    config.latent_size = json.at("latent_size").get<std::int32_t>();
    config.latent_channels = json.at("latent_channels").get<std::int32_t>();
    config.image_size = json.at("image_size").get<std::int32_t>();
    config.pad_token_id = json.at("pad_token_id").get<std::int32_t>();
    config.eos_token_id = json.at("eos_token_id").get<std::int32_t>();
    config.scaling_factor = json.at("scaling_factor").get<float>();
    config.num_train_timesteps = json.at("num_train_timesteps").get<std::int32_t>();
    config.steps_offset = json.at("steps_offset").get<std::int32_t>();
    config.alphas_cumprod = json.at("alphas_cumprod").get<std::vector<float>>();
    auto engine = [&](const char* name) {
        const auto plan = section(context.reader, name);
        return context.backend.create_module(plan.data(), plan.size(), {});
    };
    const auto tokenizer = section(context.reader, "tokenizer.json");
    return new Pipeline(engine("text.plan"), engine("unet.plan"), engine("decoder.plan"),
                        CreateWordPieceTokenizer(tokenizer.data(), tokenizer.size(), true),
                        std::move(config));
}
