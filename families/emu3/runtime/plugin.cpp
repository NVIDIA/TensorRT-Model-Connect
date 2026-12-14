/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/emu3/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <nlohmann/json.hpp>
#include <stdexcept>

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.reader.info().task != trtmc::internal::IImagesTextToText::kTask)
        throw std::invalid_argument("emu3 requires an images_text_to_text bundle");
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("emu3 does not support --kv-cache-size");
    auto section = [&](const char* name) {
        const auto* found = context.reader.find_section(name);
        if (!found || !found->length)
            throw std::runtime_error(std::string("emu3 missing ") + name);
        return context.reader.read_section(name);
    };
    const auto data = section("runtime.json");
    const auto json = nlohmann::json::parse(data.begin(), data.end());
    if (json.at("schema_version") != 1 || json.at("image_size") != 512 ||
        json.at("image_tokens") != 4160 || json.at("image_token_id") != 151646 ||
        json.at("eos_token_id") != 151850)
        throw std::invalid_argument("emu3 unsupported runtime schema");
    trtmc::emu3::Config config;
    config.capacity = json.at("capacity");
    config.vocab_size = json.at("vocab_size");
    config.image_token_id = json.at("image_token_id");
    config.eos_token_id = json.at("eos_token_id");
    config.eol_token_id = json.at("eol_token_id");
    config.code_to_token = json.at("code_to_token").get<std::vector<std::int32_t>>();
    if (config.eol_token_id != 151846 || config.code_to_token.size() != 32768)
        throw std::invalid_argument("emu3 invalid image vocabulary");
    for (std::size_t i = 0; i < config.code_to_token.size(); ++i)
        if (config.code_to_token[i] != static_cast<int>(151854 + i))
            throw std::invalid_argument("emu3 unsupported visual token mapping");
    const auto model = section("tokenizer.json");
    const auto vision = section("vision.plan");
    auto vision_module = context.backend.create_module(vision.data(), vision.size(), {});
    const auto text = section("text.plan");
    auto text_module = context.backend.create_module(text.data(), text.size(), {});
    return new trtmc::emu3::Pipeline(
        std::move(vision_module), std::move(text_module),
        trtmc::emu3::Tokenizer(nlohmann::json::parse(model.begin(), model.end())), config);
}
