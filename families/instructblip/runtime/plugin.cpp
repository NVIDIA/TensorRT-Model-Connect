/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/instructblip/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <nlohmann/json.hpp>
#include <stdexcept>

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("instructblip does not support --kv-cache-size");
    if (context.reader.info().task != trtmc::internal::IImagesTextToText::kTask)
        throw std::invalid_argument(
            "rebuild InstructBLIP bundles with the images_text_to_text Task");
    const auto value = nlohmann::json::parse(context.reader.read_section("runtime.json"));
    trtmc::instructblip::Config config;
    config.preprocessing.input_image_h = config.preprocessing.input_image_w =
        value.at("image_size");
    config.preprocessing.resample = trtmc::InstructBlipResample::kBicubic;
    config.preprocessing.image_mean = value.at("image_mean").get<std::vector<float>>();
    config.preprocessing.image_std = value.at("image_std").get<std::vector<float>>();
    config.source_capacity = value.at("source_capacity");
    config.qformer_capacity = value.at("qformer_capacity");
    config.decoder_capacity = value.at("decoder_capacity");
    config.num_queries = value.at("num_queries");
    config.num_layers = value.at("num_layers");
    config.kv_width = value.at("kv_width");
    config.vocab_size = value.at("vocab_size");
    config.decoder_start_token_id = value.at("decoder_start_token_id");
    config.eos_token_id = value.at("eos_token_id");
    config.pad_token_id = value.at("pad_token_id");
    const auto tokenizer = context.reader.read_section("tokenizer.json");
    const auto instruction = context.reader.read_section("qformer_tokenizer.json");
    auto text =
        trtmc::instructblip::CreateUnigramTokenizer(tokenizer.data(), tokenizer.size(), true);
    auto words =
        trtmc::instructblip::CreateWordPieceTokenizer(instruction.data(), instruction.size(), true);
    const auto encoder_plan = context.reader.read_section("encoder.plan");
    const auto decoder_plan = context.reader.read_section("decoder.plan");
    auto encoder = context.backend.create_module(encoder_plan.data(), encoder_plan.size(), {});
    auto decoder = context.backend.create_module(decoder_plan.data(), decoder_plan.size(), {});
    return new trtmc::instructblip::Pipeline(std::move(encoder), std::move(decoder),
                                             std::move(text), std::move(words), std::move(config));
}
