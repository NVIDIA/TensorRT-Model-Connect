/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/omnigen/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <stdexcept>

namespace {

std::vector<char> require_section(const trtmc::BundleReader& bundle, const char* name) {
    const auto* section = bundle.find_section(name);
    if (section == nullptr || section->length == 0)
        throw std::invalid_argument(std::string("OmniGen bundle section is missing: ") + name);
    return bundle.read_section(name);
}

} // namespace

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("omnigen does not support --kv-cache-size");
    if (context.reader.info().task != trtmc::internal::IImagesTextToImageEdit::kTask)
        throw std::invalid_argument("OmniGen requires images_text_to_image_edit");
    const auto config = require_section(context.reader, "runtime.json");
    const auto tokenizer = require_section(context.reader, "tokenizer.json");
    const auto loader = [&context](const char* name) {
        auto plan = require_section(context.reader, name);
        auto module =
            context.backend.create_module(plan.data(), plan.size(), trtmc::ModuleCreateOptions{});
        if (!module || !module->ok())
            throw std::runtime_error(std::string("OmniGen could not deserialize ") + name);
        module->set_timing_label(std::string("omnigen.") + name);
        return module;
    };
    return new trtmc::omnigen::Pipeline(loader, {config.data(), config.size()},
                                        {tokenizer.data(), tokenizer.size()});
}
