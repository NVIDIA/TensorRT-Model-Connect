/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/pe_audio/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <nlohmann/json.hpp>
#include <stdexcept>
extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("pe_audio does not support --kv-cache-size");
    auto section = [&](const char* name) {
        const auto* value = context.reader.find_section(name);
        if (!value || value->length == 0)
            throw std::runtime_error(std::string("pe_audio missing section: ") + name);
        return context.reader.read_section(name);
    };
    const auto data = section("runtime.json");
    const auto c = nlohmann::json::parse(data.begin(), data.end());
    if (c.at("schema_version").get<int>() != 1 || c.at("sample_rate").get<int>() != 48000 ||
        c.at("channels").get<int>() != 1 || c.at("samples").get<int>() != 96000 ||
        c.at("frames").get<int>() != 50 || c.at("hop_length").get<int>() != 1920 ||
        c.at("dim").get<int>() != 1024)
        throw std::invalid_argument("pe_audio unsupported runtime schema or audio geometry");
    const auto plan = section("features.plan");
    return new trtmc::pe_audio::Pipeline(
        context.backend.create_module(plan.data(), plan.size(), {}));
}
