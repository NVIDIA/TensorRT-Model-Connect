/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/kandinsky/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <stdexcept>

namespace {
std::vector<char> required(const trtmc::BundleReader& bundle, const char* name) {
    const auto* section = bundle.find_section(name);
    if (section == nullptr || section->length == 0)
        throw std::runtime_error(std::string("Missing Kandinsky bundle section: ") + name);
    return bundle.read_section(name);
}
} // namespace

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("kandinsky does not support --kv-cache-size");
    if (context.reader.info().task != "text_to_image")
        throw std::invalid_argument("Kandinsky requires a text_to_image bundle");
    const auto& bundle = context.reader;
    const auto raw_config = required(bundle, "runtime.json");
    const auto prior_tokens = required(bundle, "prior_tokenizer.json");
    const auto decoder_tokens = required(bundle, "decoder_tokenizer.json");
    const auto load = [&](const char* section) {
        const auto plan = required(bundle, section);
        auto module =
            context.backend.create_module(plan.data(), plan.size(), trtmc::ModuleCreateOptions{});
        if (!module || !module->ok())
            throw std::runtime_error(std::string("Failed to deserialize Kandinsky plan: ") +
                                     section);
        module->set_timing_label(std::string("kandinsky.") + section);
        return module;
    };
    return new trtmc::kandinsky::Pipeline(
        load, {prior_tokens.data(), prior_tokens.size()},
        {decoder_tokens.data(), decoder_tokens.size()},
        trtmc::kandinsky::parse_config({raw_config.data(), raw_config.size()}));
}
