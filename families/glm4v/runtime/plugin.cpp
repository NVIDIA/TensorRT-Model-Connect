/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/glm4v/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <nlohmann/json.hpp>
#include <stdexcept>

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    const auto task = context.reader.info().task;
    if (task != "vision_language_generation" && task != trtmc::internal::IImagesTextToText::kTask)
        throw std::invalid_argument("glm4v requires an image-conditioned text bundle");
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("glm4v does not support --kv-cache-size");
    auto section = [&](const char* name) {
        const auto* found = context.reader.find_section(name);
        if (!found || !found->length)
            throw std::runtime_error(std::string("glm4v missing ") + name);
        return context.reader.read_section(name);
    };
    const auto bytes = section("runtime.json");
    const auto config = nlohmann::json::parse(bytes.begin(), bytes.end());
    const std::vector<int> eos{151329, 151336, 151338, 151348};
    if (config.at("schema_version") != 1 || config.at("image_size") != 224 ||
        config.at("image_latents") != 64 ||
        config.at("eos_token_ids").get<std::vector<int>>() != eos)
        throw std::invalid_argument("glm4v unsupported runtime schema");
    trtmc::glm4v::Config geometry;
    geometry.primary_task = task;
    const auto& hidden = config.at("hidden_size");
    if (!hidden.is_number_integer() || hidden <= 0 || hidden > INT32_MAX ||
        config.at("capacity") != geometry.capacity ||
        config.at("vocab_size") != geometry.vocab_size)
        throw std::invalid_argument("glm4v unsupported text profile");
    geometry.hidden_size = hidden.get<int>();
    const auto tokenizer = section("tokenizer.json");
    const auto vision = section("vision.plan");
    auto vision_module = context.backend.create_module(vision.data(), vision.size(), {});
    const auto text = section("text.plan");
    auto text_module = context.backend.create_module(text.data(), text.size(), {});
    return new trtmc::glm4v::Pipeline(
        std::move(vision_module), std::move(text_module),
        trtmc::glm4v::Tokenizer(nlohmann::json::parse(tokenizer.begin(), tokenizer.end())),
        geometry);
}
