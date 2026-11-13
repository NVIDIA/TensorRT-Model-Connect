/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/janus/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <nlohmann/json.hpp>
#include <stdexcept>

namespace trtmc::janus {
namespace {

std::vector<char> section(const BundleReader& reader, const char* name) {
    const auto* entry = reader.find_section(name);
    if (!entry || entry->length == 0)
        throw std::runtime_error(std::string("janus missing bundle section: ") + name);
    return reader.read_section(name);
}

} // namespace
} // namespace trtmc::janus

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("janus does not support --kv-cache-size");
    if (context.reader.info().task != trtmc::internal::IImageToSpatialFeatures::kTask)
        throw std::invalid_argument("janus bundle declares an unsupported task");
    const auto raw = trtmc::janus::section(context.reader, "runtime.json");
    const auto config = nlohmann::json::parse(raw.begin(), raw.end());
    trtmc::janus::RuntimeConfig runtime;
    runtime.preprocess.input_image_h = config.at("input_image_h").get<std::int32_t>();
    runtime.preprocess.input_image_w = config.at("input_image_w").get<std::int32_t>();
    runtime.preprocess.min_size = config.at("min_size").get<std::int32_t>();
    runtime.preprocess.resample = trtmc::janus::JanusResample::kBicubic;
    runtime.preprocess.image_mean = config.at("image_mean").get<std::vector<float>>();
    runtime.preprocess.image_std = config.at("image_std").get<std::vector<float>>();
    for (const auto& output : config.at("outputs")) {
        runtime.outputs.push_back({output.at("name").get<std::string>(),
                                   output.at("channels").get<std::int32_t>(),
                                   output.at("stride").get<std::int32_t>()});
    }
    if (config.at("resample").get<std::int32_t>() != 3)
        throw std::invalid_argument("janus requires bicubic aspect-preserving resize and padding");
    const auto plan = trtmc::janus::section(context.reader, "model.plan");
    auto engine =
        context.backend.create_module(plan.data(), plan.size(), trtmc::ModuleCreateOptions{});
    return new trtmc::janus::Pipeline(std::move(engine), std::move(runtime));
}
