/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/lumina2/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <stdexcept>

namespace {

std::vector<char> section(const trtmc::BundleReader& bundle, const std::string& name) {
    const auto* info = bundle.find_section(name);
    if (!info || !info->length)
        throw std::invalid_argument("Lumina 2 bundle section is missing or empty: " + name);
    return bundle.read_section(name);
}

} // namespace

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    using namespace trtmc::lumina2;
    const auto& bundle = context.reader;
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("lumina2 does not support --kv-cache-size");
    if (bundle.info().task != trtmc::internal::ITextToImage::kTask)
        throw std::invalid_argument("Lumina 2 requires text_to_image");
    const auto runtime = section(bundle, "runtime.json");
    const auto dimensions = parse_dimensions({runtime.data(), runtime.size()});
    const auto tokenizer = section(bundle, "tokenizer.json");
    const ModuleLoader load = [&](const std::string& name) {
        const auto plan = section(bundle, name);
        auto module =
            context.backend.create_module(plan.data(), plan.size(), trtmc::ModuleCreateOptions{});
        if (!module || !module->ok())
            throw std::runtime_error("Lumina 2 could not load " + name);
        module->set_timing_label("lumina2." + name);
        return module;
    };
    return new Pipeline(load, Tokenizer({tokenizer.data(), tokenizer.size()}), dimensions);
}
