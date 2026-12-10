/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/idefics2/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <nlohmann/json.hpp>
#include <stdexcept>

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    const auto& primary = context.reader.info().task;
    if (primary != trtmc::IVisionLanguageGeneration::kTask &&
        primary != trtmc::internal::IImagesTextToText::kTask)
        throw std::invalid_argument("unsupported idefics2 bundle Task");
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("idefics2 does not support --kv-cache-size");
    auto section = [&](const char* name) {
        const auto* found = context.reader.find_section(name);
        if (!found || !found->length)
            throw std::runtime_error(std::string("idefics2 missing ") + name);
        return context.reader.read_section(name);
    };
    const auto data = section("runtime.json");
    const auto json = nlohmann::json::parse(data.begin(), data.end());
    if (json.at("schema_version") != 1 || json.at("image_crops") != 5 ||
        json.at("crop_size") != 378 || json.at("image_latents") != 64 ||
        json.at("bos_token_id") != 1 || json.at("eos_token_id") != 2)
        throw std::invalid_argument("idefics2 unsupported runtime schema");
    trtmc::idefics2::Config config;
    auto dimension = [&](const char* field) {
        const auto& value = json.at(field);
        if (!value.is_number_integer() || value < 1 || value > INT32_MAX)
            throw std::invalid_argument(std::string("invalid idefics2 dimension: ") + field);
        return value.get<int>();
    };
    config.capacity = dimension("capacity");
    config.hidden_size = dimension("hidden_size");
    config.vocab_size = dimension("vocab_size");
    const auto model = section("tokenizer.model");
    const auto vision = section("vision.plan");
    auto vision_module = context.backend.create_module(vision.data(), vision.size(), {});
    const auto text = section("text.plan");
    auto text_module = context.backend.create_module(text.data(), text.size(), {});
    return new trtmc::idefics2::Pipeline(
        std::move(vision_module), std::move(text_module),
        trtmc::idefics2::Tokenizer(std::string(model.begin(), model.end())), config, primary);
}
