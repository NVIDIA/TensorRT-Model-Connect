/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/xcodec/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <nlohmann/json.hpp>
#include <set>
#include <stdexcept>

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("xcodec does not support --kv-cache-size");
    auto section = [&](const char* name) {
        const auto* found = context.reader.find_section(name);
        if (!found || !found->length)
            throw std::runtime_error(std::string("xcodec missing ") + name);
        return context.reader.read_section(name);
    };
    const auto* manifest = context.reader.find_section("runtime.json");
    if (!manifest || manifest->length > 4096)
        throw std::invalid_argument("xcodec missing or oversized runtime manifest");
    const auto bytes = section("runtime.json");
    if (std::find(bytes.begin(), bytes.end(), 0) != bytes.end())
        throw std::invalid_argument("xcodec runtime manifest contains a NUL");
    using Json = nlohmann::json;
    std::set<std::string> keys;
    const auto unique = [&](int depth, Json::parse_event_t event, Json& value) {
        if (depth == 1 && event == Json::parse_event_t::key &&
            !keys.insert(value.get_ref<const std::string&>()).second)
            throw std::invalid_argument("xcodec duplicate runtime field");
        return true;
    };
    const auto json = Json::parse(bytes.begin(), bytes.end(), unique);
    trtmc::xcodec::Config config;
    const auto require = [&](const char* key, int expected) {
        const auto& value = json.at(key);
        if (!value.is_number_unsigned() ||
            value.get<std::uint64_t>() != static_cast<std::uint64_t>(expected))
            throw std::invalid_argument(std::string("xcodec invalid runtime field: ") + key);
    };
    require("schema_version", 1);
    require("channels", 1);
    require("sample_rate", config.sample_rate);
    require("codebooks", config.codebooks);
    require("codebook_size", config.codebook_size);
    require("hop_length", config.hop);
    require("max_samples", config.max_samples);
    config.codec_id = json.at("codec_id").get<std::string>();
    const auto encoder = section("encode.plan");
    auto encoder_module = context.backend.create_module(encoder.data(), encoder.size(), {});
    const auto decoder = section("decode.plan");
    auto decoder_module = context.backend.create_module(decoder.data(), decoder.size(), {});
    return new trtmc::xcodec::Pipeline(std::move(encoder_module), std::move(decoder_module),
                                       std::move(config));
}
