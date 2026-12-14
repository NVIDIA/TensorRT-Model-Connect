/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/swiftformer/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace trtmc::swiftformer {
namespace {

std::vector<char> require_section(const BundleReader& bundle, const char* name) {
    const auto* section = bundle.find_section(name);
    if (section == nullptr || section->length == 0)
        throw std::runtime_error("bundle section is missing or empty: " + std::string(name));
    return bundle.read_section(name);
}

std::string require_task(const BundleReader& bundle) {
    const auto& task = bundle.info().task;
    if (task != internal::IImageToClassScores::kTask)
        throw std::runtime_error("swiftformer bundle declares an unsupported task: " + task);
    return task;
}

} // namespace
} // namespace trtmc::swiftformer

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("swiftformer does not support --kv-cache-size");
    const auto config_data = trtmc::swiftformer::require_section(context.reader, "runtime.json");
    const auto plan = trtmc::swiftformer::require_section(context.reader, "model.plan");

    auto config =
        trtmc::swiftformer::parse_runtime_config({config_data.data(), config_data.size()});
    auto primary_task = trtmc::swiftformer::require_task(context.reader);
    trtmc::ModuleCreateOptions options{};
    auto engine = context.backend.create_module(plan.data(), plan.size(), options);
    if (!engine || !engine->ok())
        throw std::runtime_error("swiftformer engine failed to load");
    return new trtmc::swiftformer::Pipeline(std::move(engine), std::move(config),
                                            std::move(primary_task));
}
