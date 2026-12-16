/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/imagegpt/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <nlohmann/json.hpp>
#include <stdexcept>

namespace trtmc::imagegpt {
namespace {

std::vector<char> section(const BundleReader& reader, const char* name) {
    const auto* entry = reader.find_section(name);
    if (!entry || entry->length == 0)
        throw std::runtime_error(std::string("imagegpt missing bundle section: ") + name);
    return reader.read_section(name);
}

} // namespace
} // namespace trtmc::imagegpt

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("imagegpt does not support --kv-cache-size");
    if (context.reader.info().task != trtmc::internal::IImageToTokenFeatures::kTask)
        throw std::invalid_argument("imagegpt bundle declares an unsupported task");
    const auto raw = trtmc::imagegpt::section(context.reader, "runtime.json");
    const auto config = nlohmann::json::parse(raw.begin(), raw.end());
    trtmc::imagegpt::RuntimeConfig runtime;
    runtime.preprocess.image_size = config.at("image_size").get<std::int32_t>();
    runtime.preprocess.clusters = config.at("clusters").get<std::vector<std::array<double, 3>>>();
    runtime.hidden_size = config.at("hidden_size").get<std::int32_t>();
    if (config.at("resample").get<std::int32_t>() != 2)
        throw std::invalid_argument("imagegpt requires bilinear resize");
    const auto plan = trtmc::imagegpt::section(context.reader, "model.plan");
    auto engine =
        context.backend.create_module(plan.data(), plan.size(), trtmc::ModuleCreateOptions{});
    return new trtmc::imagegpt::Pipeline(std::move(engine), std::move(runtime));
}
