/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/granite4_vision/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <nlohmann/json.hpp>
#include <stdexcept>

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    const auto task = context.reader.info().task;
    if (task != "vision_language_generation" && task != trtmc::internal::IImagesTextToText::kTask)
        throw std::invalid_argument("granite4_vision requires an image-conditioned text bundle");
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("granite4_vision does not support --kv-cache-size");
    auto section = [&](const char* name) {
        const auto* found = context.reader.find_section(name);
        if (!found || !found->length)
            throw std::runtime_error(std::string("granite4_vision missing ") + name);
        return context.reader.read_section(name);
    };
    const auto data = section("runtime.json");
    const auto json = nlohmann::json::parse(data.begin(), data.end());
    if (json.at("schema_version") != 1 || json.at("image_size") != 384 ||
        json.at("image_tokens") != 300 || json.at("image_token_id") != 100266 ||
        json.at("eos_token_id") != 100257)
        throw std::invalid_argument("granite4_vision unsupported runtime schema");
    trtmc::granite4_vision::Config config;
    config.primary_task = task;
    const auto& hidden = json.at("hidden_size");
    if (!hidden.is_number_integer() || hidden <= 0 || hidden > INT32_MAX ||
        json.at("capacity") != config.capacity || json.at("vocab_size") != config.vocab_size)
        throw std::invalid_argument("granite4_vision unsupported text profile");
    config.hidden_size = hidden.get<int>();
    config.feature_layers = {9, 6, 3, 0, 12, 15, 18, 21};
    if (json.at("feature_layers") != config.feature_layers)
        throw std::invalid_argument("granite4_vision unsupported feature layers");
    config.mean = json.at("image_mean").get<std::vector<float>>();
    config.standard_deviation = json.at("image_std").get<std::vector<float>>();
    if (config.mean != std::vector<float>{.5F, .5F, .5F} ||
        config.standard_deviation != std::vector<float>{.5F, .5F, .5F})
        throw std::invalid_argument("granite4_vision unsupported normalization");
    const auto model = section("tokenizer.json");
    const auto vision = section("vision.plan");
    auto vision_module = context.backend.create_module(vision.data(), vision.size(), {});
    const auto text = section("text.plan");
    auto text_module = context.backend.create_module(text.data(), text.size(), {});
    return new trtmc::granite4_vision::Pipeline(
        std::move(vision_module), std::move(text_module),
        trtmc::granite4_vision::Tokenizer(nlohmann::json::parse(model.begin(), model.end())),
        config);
}
