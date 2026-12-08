/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/cogvideo/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <stdexcept>
#include <string>

namespace {

std::vector<char> require_section(const trtmc::BundleReader& bundle, const std::string& name) {
    const auto* section = bundle.find_section(name);
    if (section == nullptr || section->length == 0)
        throw std::runtime_error("CogVideoX bundle section is missing or empty: " + name);
    return bundle.read_section(name);
}

} // namespace

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("cogvideo does not support --kv-cache-size");
    if (context.reader.info().task != trtmc::internal::ITextToVideo::kTask)
        throw std::invalid_argument("cogvideo bundles serve only text_to_video");
    const auto runtime_bytes = require_section(context.reader, "runtime.json");
    const auto tokenizer_bytes = require_section(context.reader, "tokenizer.json");
    auto config = trtmc::cogvideo::parse_runtime_config(
        std::string_view(runtime_bytes.data(), runtime_bytes.size()));
    trtmc::cogvideo::T5Tokenizer tokenizer(tokenizer_bytes.data(), tokenizer_bytes.size(),
                                           config.text_vocab_size);

    // Copy BundleReader by value so deferred section loading outlives FamilyContext.
    auto& backend = context.backend;
    const trtmc::BundleReader reader = context.reader;
    trtmc::cogvideo::ModuleLoader loader = [&backend, reader](const std::string& name) {
        const auto plan = require_section(reader, name);
        auto module = backend.create_module(plan.data(), plan.size(), trtmc::ModuleCreateOptions{});
        if (!module || !module->ok())
            throw std::runtime_error("CogVideoX could not deserialize " + name);
        module->set_timing_label("cogvideo." + name);
        return module;
    };
    return new trtmc::cogvideo::CogVideoPipeline(std::move(loader), std::move(tokenizer),
                                                 std::move(config));
}
