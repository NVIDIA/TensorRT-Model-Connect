/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/dit/runtime/config_loader.h"
#include "families/dit/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

std::vector<char> require_section(const trtmc::BundleReader& bundle, const std::string& name,
                                  std::size_t max_bytes = std::numeric_limits<std::size_t>::max()) {
    const auto* section = bundle.find_section(name);
    if (section == nullptr || section->length == 0)
        throw std::runtime_error("DiT bundle section is missing or empty: " + name);
    if (section->length > max_bytes)
        throw std::invalid_argument("DiT bundle section exceeds maximum allowed size: " + name);
    return bundle.read_section(name);
}

} // namespace

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("dit does not support --kv-cache-size");
    if (std::string(context.backend.name()) != "trt")
        throw std::invalid_argument("dit requires the TensorRT backend");
    if (context.reader.info().family != "dit")
        throw std::invalid_argument("dit plugin refuses non-dit bundle header");
    if (context.reader.info().task != trtmc::internal::ITextToImage::kTask)
        throw std::invalid_argument("dit bundles serve only text_to_image");

    const auto runtime_bytes =
        require_section(context.reader, "runtime.json", trtmc::dit::kMaxRuntimeJsonBytes);
    auto metadata = trtmc::dit::parse_runtime_metadata(runtime_bytes.data(), runtime_bytes.size());

    // The caller supplies a trusted bundle opened by BundleReader; the plugin validates header
    // identity, section byte caps, metadata bounds, and engine I/O contracts.
    auto& backend = context.backend;
    const auto& reader = context.reader;
    const trtmc::dit::ModuleLoader loader = [&backend, &reader](const std::string& name) {
        const std::size_t max_plan_bytes = (name == "transformer.plan")
                                               ? trtmc::dit::kMaxTransformerPlanBytes
                                               : trtmc::dit::kMaxVaePlanBytes;
        const auto plan = require_section(reader, name, max_plan_bytes);
        auto module = backend.create_module(plan.data(), plan.size(), trtmc::ModuleCreateOptions{});
        if (!module || !module->ok())
            throw std::runtime_error("DiT failed to deserialize engine section: " + name);
        module->set_timing_label("dit." + name);
        return module;
    };
    return new trtmc::dit::Pipeline(std::move(metadata), loader);
}
