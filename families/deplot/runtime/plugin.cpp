/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/deplot/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <nlohmann/json.hpp>
#include <stdexcept>

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.reader.info().task != trtmc::internal::IImagesTextToText::kTask)
        throw std::invalid_argument("deplot requires an images_text_to_text bundle");
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("deplot does not support --kv-cache-size");
    const auto value = nlohmann::json::parse(context.reader.read_section("runtime.json"));
    if (value.at("schema_version").get<int>() != 1)
        throw std::invalid_argument("deplot unsupported runtime schema");
    trtmc::deplot::Config config;
    config.fixed_prompt = value.at("fixed_prompt");
    config.decoder_capacity = value.at("decoder_capacity");
    config.num_layers = value.at("num_layers");
    config.kv_width = value.at("kv_width");
    config.vocab_size = value.at("vocab_size");
    config.decoder_start_token_id = value.at("decoder_start_token_id");
    config.eos_token_id = value.at("eos_token_id");
    config.preprocessing.max_patches = value.at("max_patches");
    config.preprocessing.patch_size = value.at("patch_size");
    config.preprocessing.header_height = value.at("header_height");
    config.preprocessing.header_width = value.at("header_width");
    const auto header = context.reader.read_section("header.rgb");
    config.preprocessing.header.assign(header.begin(), header.end());
    const auto encoded_tokenizer = context.reader.read_section("tokenizer.json");
    auto tokenizer = trtmc::deplot::CreateUnigramTokenizer(encoded_tokenizer.data(),
                                                           encoded_tokenizer.size(), true);
    const auto encoder_plan = context.reader.read_section("encoder.plan");
    const auto decoder_plan = context.reader.read_section("decoder.plan");
    auto encoder = context.backend.create_module(encoder_plan.data(), encoder_plan.size(), {});
    auto decoder = context.backend.create_module(decoder_plan.data(), decoder_plan.size(), {});
    return new trtmc::deplot::Pipeline(std::move(encoder), std::move(decoder), std::move(tokenizer),
                                       std::move(config));
}
