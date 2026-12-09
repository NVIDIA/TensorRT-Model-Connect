/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/llava_next_video/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <nlohmann/json.hpp>
#include <stdexcept>
extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.reader.info().task != trtmc::internal::IVideoTextToText::kTask)
        throw std::invalid_argument("llava_next_video requires a video_text_to_text bundle");
    if (context.kv_cache_size_bytes)
        throw std::invalid_argument("llava_next_video does not support --kv-cache-size");
    auto section = [&](const char* name) {
        const auto* p = context.reader.find_section(name);
        if (!p || !p->length)
            throw std::runtime_error(std::string("llava_next_video missing ") + name);
        return context.reader.read_section(name);
    };
    const auto bytes = section("runtime.json");
    const auto j = nlohmann::json::parse(bytes.begin(), bytes.end());
    const auto schema = j.at("schema_version").get<int>();
    if ((schema != 1 && schema != 2) || j.at("capacity") != 512 || j.at("num_frames") != 2 ||
        j.at("image_size") != 336 || j.at("video_tokens") != 288 ||
        j.at("video_token_id") != 32000 || j.at("eos_token_id") != 2)
        throw std::invalid_argument("llava_next_video unsupported runtime schema");
    trtmc::llava_next_video::Config c;
    c.indexed_video_positions = schema == 2;
    c.hidden_size = j.at("hidden_size");
    c.vocab_size = j.at("vocab_size");
    c.mean = j.at("mean").get<std::vector<float>>();
    c.standard_deviation = j.at("std").get<std::vector<float>>();
    const auto vision = section("vision.plan"), text = section("text.plan"),
               tokenizer = section("tokenizer.model");
    auto v = context.backend.create_module(vision.data(), vision.size(), {});
    auto t = context.backend.create_module(text.data(), text.size(), {});
    return new trtmc::llava_next_video::Pipeline(
        std::move(v), std::move(t),
        trtmc::llava_next_video::Tokenizer(std::string(tokenizer.begin(), tokenizer.end())),
        std::move(c));
}
