/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/sapiens2/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <array>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <utility>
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
    for (const auto& [field, expected] :
         std::array<std::pair<const char*, int>, 6>{{{"schema_version", 1},
                                                     {"height", 1024},
                                                     {"width", 768},
                                                     {"heatmap_height", 256},
                                                     {"heatmap_width", 192},
                                                     {"keypoints", 308}}}) {
        const auto& value = c.at(field);
        if (!value.is_number_integer() || value != expected)
            throw std::invalid_argument(std::string("sapiens2 unsupported runtime field: ") +
                                        field);
    }
    auto module = [&](const char* name) {
        const auto bytes = section(name);
        return context.backend.create_module(bytes.data(), bytes.size(), {});
    };
    return new trtmc::sapiens2::Pipeline(module("pose.plan"), module("postprocess.plan"),
                                         c.at("image_mean").get<std::array<float, 3>>(),
                                         c.at("image_std").get<std::array<float, 3>>());
}
