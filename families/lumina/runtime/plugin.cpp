/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/lumina/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace {

std::vector<char> require_section(const trtmc::BundleReader& bundle, const std::string& name) {
    const auto* section = bundle.find_section(name);
    if (section == nullptr || section->length == 0)
        throw std::runtime_error("Lumina-Next bundle section is missing or empty: " + name);
    return bundle.read_section(name);
}

} // namespace

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("lumina does not support --kv-cache-size");
    if (context.reader.info().task != trtmc::internal::ITextToImage::kTask)
        throw std::invalid_argument("lumina bundles serve only text_to_image");
    const auto tokens = require_section(context.reader, "tokenizer.bpe");
    auto& backend = context.backend;
    const auto& reader = context.reader;
    const trtmc::lumina::ModuleLoader loader = [&backend, &reader](const std::string& name) {
        const auto plan = require_section(reader, name);
        auto module = backend.create_module(plan.data(), plan.size(), trtmc::ModuleCreateOptions{});
        if (!module || !module->ok())
            throw std::runtime_error("Lumina-Next could not deserialize " + name);
        module->set_timing_label("lumina." + name);
        return module;
    };
    auto tokenizer =
        trtmc::lumina::parse_tokenizer_asset(std::string_view(tokens.data(), tokens.size()));
    return new trtmc::lumina::Pipeline(loader,
                                       trtmc::lumina::LuminaBpeTokenizer(std::move(tokenizer)));
}
