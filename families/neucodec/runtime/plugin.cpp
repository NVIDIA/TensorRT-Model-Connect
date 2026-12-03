/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <nlohmann/json.hpp>
#include <stdexcept>

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("neucodec does not support --kv-cache-size");
    if (context.reader.info().task != "audio_codebook_tokens_to_audio")
        throw std::invalid_argument("NeuCodec requires audio_codebook_tokens_to_audio");
    auto section = [&](const char* name) {
        const auto* found = context.reader.find_section(name);
        if (!found || !found->length)
            throw std::runtime_error(std::string("NeuCodec bundle lacks ") + name);
        return context.reader.read_section(name);
    };
    const auto raw = section("runtime.json");
    const auto config = nlohmann::json::parse(raw.begin(), raw.end());
    auto integer = [&](const char* name, std::int64_t maximum) {
        const auto& value = config.at(name);
        if (!value.is_number_integer() || value < 1 || value > maximum)
            throw std::runtime_error(std::string("Invalid NeuCodec profile field: ") + name);
        return value.get<std::int64_t>();
    };
    const auto frames = integer("frames", 250);
    const auto vocabulary = integer("vocabulary_size", 65536);
    if (integer("codebooks", 1) != 1 || integer("samples", 120000) != frames * 480 ||
        integer("sample_rate", 24000) != 24000)
        throw std::runtime_error("NeuCodec bundle has inconsistent audio metadata");
    const auto plan = section("decoder.plan");
    auto decoder = context.backend.create_module(plan.data(), plan.size(), {});
    return new trtmc::neucodec::Pipeline(std::move(decoder),
                                         {frames, static_cast<std::int32_t>(vocabulary)});
}
