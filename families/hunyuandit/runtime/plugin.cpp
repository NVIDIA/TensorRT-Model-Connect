/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/hunyuandit/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <stdexcept>
#include <string>

namespace {

std::vector<char> require_section(const trtmc::BundleReader& bundle, const std::string& name) {
    const auto* section = bundle.find_section(name);
    if (section == nullptr || section->length == 0)
        throw std::runtime_error("HunyuanDiT bundle section is missing or empty: " + name);
    return bundle.read_section(name);
}

} // namespace

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("hunyuandit does not support --kv-cache-size");
    if (context.reader.info().task != trtmc::internal::ITextToImage::kTask)
        throw std::invalid_argument("hunyuandit bundles serve only text_to_image");
    const auto bert = require_section(context.reader, "bert_tokenizer.json");
    const auto t5 = require_section(context.reader, "t5_tokenizer.json");
    auto& backend = context.backend;
    const auto& reader = context.reader;
    const trtmc::hunyuandit::ModuleLoader loader = [&backend, &reader](const std::string& name) {
        const auto plan = require_section(reader, name);
        auto module = backend.create_module(plan.data(), plan.size(), trtmc::ModuleCreateOptions{});
        if (!module || !module->ok())
            throw std::runtime_error("HunyuanDiT could not deserialize " + name);
        module->set_timing_label("hunyuandit." + name);
        return module;
    };
    return new trtmc::hunyuandit::Pipeline(
        loader, trtmc::hunyuandit::CreateWordPieceTokenizer(bert.data(), bert.size()),
        trtmc::hunyuandit::T5Tokenizer(t5.data(), t5.size()));
}
