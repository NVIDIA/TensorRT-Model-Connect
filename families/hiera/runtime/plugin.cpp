/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/hiera/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <nlohmann/json.hpp>
#include <stdexcept>

namespace trtmc::hiera {
namespace {

std::vector<char> section(const BundleReader& reader, const char* name) {
    const auto* entry = reader.find_section(name);
    if (!entry || entry->length == 0)
        throw std::runtime_error(std::string("hiera missing bundle section: ") + name);
    return reader.read_section(name);
}

} // namespace
} // namespace trtmc::hiera

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("hiera does not support --kv-cache-size");
    if (context.reader.info().task != trtmc::internal::IImageToPooledFeatures::kTask)
        throw std::invalid_argument("hiera bundle declares an unsupported task");
    const auto raw = trtmc::hiera::section(context.reader, "runtime.json");
    const auto config = nlohmann::json::parse(raw.begin(), raw.end());
    trtmc::hiera::RuntimeConfig runtime;
    runtime.preprocess.input_image_h = config.at("input_image_h").get<std::int32_t>();
    runtime.preprocess.input_image_w = config.at("input_image_w").get<std::int32_t>();
    runtime.preprocess.shortest_edge = config.at("shortest_edge").get<std::int32_t>();
    runtime.preprocess.image_mean = config.at("image_mean").get<std::vector<float>>();
    runtime.preprocess.image_std = config.at("image_std").get<std::vector<float>>();
    runtime.hidden_size = config.at("hidden_size").get<std::int32_t>();
    if (config.at("resample").get<std::int32_t>() != 3)
        throw std::invalid_argument("hiera requires bicubic resize");
    const auto plan = trtmc::hiera::section(context.reader, "model.plan");
    auto engine =
        context.backend.create_module(plan.data(), plan.size(), trtmc::ModuleCreateOptions{});
    return new trtmc::hiera::Pipeline(std::move(engine), std::move(runtime));
}
