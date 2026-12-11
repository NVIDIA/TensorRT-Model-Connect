/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/sana_video/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

std::vector<char> require_section(const trtmc::BundleReader& bundle, const std::string& name) {
    const auto* section = bundle.find_section(name);
    if (!section || section->length == 0)
        throw std::runtime_error("missing SANA-Video bundle section: " + name);
    return bundle.read_section(name);
}

} // namespace

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("sana_video does not support --kv-cache-size");
    if (context.reader.info().task != trtmc::internal::ITextToVideo::kTask)
        throw std::invalid_argument("SANA-Video requires text_to_video");

    const auto settings = require_section(context.reader, "runtime.json");
    auto geometry = trtmc::sana_video::parse_geometry({settings.data(), settings.size()});
    const auto bytes = require_section(context.reader, "tokenizer.json");
    trtmc::sana_video::Tokenizer tokenizer({bytes.data(), bytes.size()});

    const auto reader = context.reader;
    auto& backend = context.backend;
    auto loader = [reader, &backend](const std::string& name) {
        const auto plan = require_section(reader, name);
        auto module = backend.create_module(plan.data(), plan.size(), trtmc::ModuleCreateOptions{});
        if (!module || !module->ok())
            throw std::runtime_error("could not deserialize SANA-Video " + name);
        module->set_timing_label("sana_video." + name);
        return module;
    };
    return new trtmc::sana_video::Pipeline(std::move(loader), std::move(tokenizer),
                                           std::move(geometry));
}
