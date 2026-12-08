/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/git/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <nlohmann/json.hpp>
#include <stdexcept>

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("git does not support --kv-cache-size");
    auto section = [&](const char* name) {
        const auto* found = context.reader.find_section(name);
        if (!found || found->length == 0)
            throw std::runtime_error(std::string("git missing section: ") + name);
        return context.reader.read_section(name);
    };
    const auto data = section("runtime.json");
    const auto json = nlohmann::json::parse(data.begin(), data.end());
    const auto& schema_version = json.at("schema_version");
    if (!schema_version.is_number_integer() || schema_version != 1)
        throw std::invalid_argument("git unsupported runtime schema");
    trtmc::git::Config config;
    config.hidden_size = json.at("hidden_size");
    config.num_layers = json.at("num_layers");
    config.visual_tokens = json.at("visual_tokens");
    config.max_sequence_length = json.at("max_sequence_length");
    config.vocab_size = json.at("vocab_size");
    config.bos_token_id = json.at("bos_token_id");
    config.eos_token_id = json.at("eos_token_id");
    config.preprocess.input_image_h = config.preprocess.input_image_w = json.at("image_size");
    config.preprocess.shortest_edge = json.at("shortest_edge");
    config.preprocess.image_mean = json.at("image_mean").get<std::vector<float>>();
    config.preprocess.image_std = json.at("image_std").get<std::vector<float>>();
    config.preprocess.resample = static_cast<trtmc::GitResample>(json.at("resample").get<int>());
    const auto vision = section("vision.plan"), prefill = section("prefill.plan"),
               decoder = section("decoder.plan");
    const auto tokenizer = section("tokenizer.json");
    return new trtmc::git::Pipeline(
        context.backend.create_module(vision.data(), vision.size(), {}),
        context.backend.create_module(prefill.data(), prefill.size(), {}),
        context.backend.create_module(decoder.data(), decoder.size(), {}),
        trtmc::git::CreateWordPieceTokenizer(tokenizer.data(), tokenizer.size(), true),
        std::move(config));
}
