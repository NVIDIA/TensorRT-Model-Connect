/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/sapiens2/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <nlohmann/json.hpp>
#include <stdexcept>
extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("sapiens2 does not support --kv-cache-size");
    auto section = [&](const char* name) {
        const auto* value = context.reader.find_section(name);
        if (!value || value->length == 0)
            throw std::runtime_error(std::string("sapiens2 missing section: ") + name);
        return context.reader.read_section(name);
    };
    const auto data = section("runtime.json");
    const auto c = nlohmann::json::parse(data.begin(), data.end());
    if (c.at("schema_version").get<int>() != 1 || c.at("height").get<int>() != 1024 ||
        c.at("width").get<int>() != 768 || c.at("heatmap_height").get<int>() != 256 ||
        c.at("heatmap_width").get<int>() != 192 || c.at("keypoints").get<int>() != 308)
        throw std::invalid_argument("sapiens2 unsupported runtime schema or pose geometry");
    auto module = [&](const char* name) {
        const auto bytes = section(name);
        return context.backend.create_module(bytes.data(), bytes.size(), {});
    };
    return new trtmc::sapiens2::Pipeline(module("pose.plan"), module("postprocess.plan"),
                                         c.at("image_mean").get<std::array<float, 3>>(),
                                         c.at("image_std").get<std::array<float, 3>>());
}
