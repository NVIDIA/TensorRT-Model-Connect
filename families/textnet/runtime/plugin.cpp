/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/textnet/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <nlohmann/json.hpp>
#include <stdexcept>

namespace trtmc::textnet {
namespace {

std::vector<char> section(const BundleReader& reader, const char* name) {
    const auto* entry = reader.find_section(name);
    if (!entry || entry->length == 0)
        throw std::runtime_error(std::string("textnet missing bundle section: ") + name);
    return reader.read_section(name);
}

} // namespace
} // namespace trtmc::textnet

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("textnet does not support --kv-cache-size");
    if (context.reader.info().task != trtmc::internal::IImageToSpatialFeatures::kTask)
        throw std::invalid_argument("textnet bundle declares an unsupported task");
    const auto raw = trtmc::textnet::section(context.reader, "runtime.json");
    const auto config = nlohmann::json::parse(raw.begin(), raw.end());
    trtmc::textnet::RuntimeConfig runtime;
    runtime.preprocess.shortest_edge = config.at("shortest_edge").get<std::int32_t>();
    runtime.preprocess.max_image_side = config.at("max_image_side").get<std::int32_t>();
    runtime.preprocess.image_mean = config.at("image_mean").get<std::vector<float>>();
    runtime.preprocess.image_std = config.at("image_std").get<std::vector<float>>();
    for (const auto& output : config.at("outputs")) {
        runtime.outputs.push_back({output.at("name").get<std::string>(),
                                   output.at("channels").get<std::int32_t>(),
                                   output.at("stride").get<std::int32_t>()});
    }
    if (config.at("resample").get<std::int32_t>() != 2 ||
        config.at("size_divisor").get<std::int32_t>() != 32)
        throw std::invalid_argument("textnet requires bilinear resize to multiples of 32");
    const auto plan = trtmc::textnet::section(context.reader, "model.plan");
    auto engine =
        context.backend.create_module(plan.data(), plan.size(), trtmc::ModuleCreateOptions{});
    return new trtmc::textnet::Pipeline(std::move(engine), std::move(runtime));
}
