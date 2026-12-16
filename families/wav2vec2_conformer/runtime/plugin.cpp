/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/wav2vec2_conformer/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <nlohmann/json.hpp>
#include <stdexcept>

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    namespace conformer = trtmc::wav2vec2_conformer;
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("wav2vec2_conformer does not support --kv-cache-size");
    auto section = [&](const char* name) {
        const auto* found = context.reader.find_section(name);
        if (!found || found->length == 0)
            throw std::runtime_error(std::string("wav2vec2_conformer missing section: ") + name);
        return context.reader.read_section(name);
    };
    const auto data = section("runtime.json");
    const auto json = nlohmann::json::parse(data.begin(), data.end());
    if (json.at("schema_version").get<int>() != 1)
        throw std::invalid_argument("wav2vec2_conformer unsupported runtime schema");
    conformer::Config config;
    config.labels = json.at("labels").get<std::vector<std::string>>();
    config.blank_id = json.at("blank_id");
    config.max_frames = json.at("max_frames");
    config.min_samples = json.at("min_samples");
    config.max_samples = json.at("max_samples");
    config.sample_rate = json.at("sample_rate");
    const auto plan = section("model.plan");
    return new conformer::Pipeline(context.backend.create_module(plan.data(), plan.size(), {}),
                                   std::move(config));
}
