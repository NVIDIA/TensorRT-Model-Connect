/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/mochi/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"

#include <algorithm>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace {

std::vector<char> require_section(const trtmc::BundleReader& bundle, const std::string& name) {
    const auto* section = bundle.find_section(name);
    if (section == nullptr || section->length == 0)
        throw std::runtime_error("Mochi bundle section is missing or empty: " + name);
    return bundle.read_section(name);
}

std::int32_t dimension(const nlohmann::json& config, const char* name) {
    const auto& value = config.at(name);
    if (!value.is_number_integer() ||
        (value.is_number_unsigned() && value.get<std::uint64_t>() > 848))
        throw std::invalid_argument(std::string("invalid Mochi bundle dimension: ") + name);
    const auto size = value.get<std::int64_t>();
    if (size < 1 || size > 848)
        throw std::invalid_argument(std::string("invalid Mochi bundle dimension: ") + name);
    return static_cast<std::int32_t>(size);
}

} // namespace

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    using namespace trtmc;
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("mochi does not support --kv-cache-size");
    if (context.reader.info().task != internal::ITextToVideo::kTask)
        throw std::invalid_argument("Mochi requires the text_to_video Task");
    const auto config_bytes = require_section(context.reader, "runtime.json");
    if (std::find(config_bytes.begin(), config_bytes.end(), '\0') != config_bytes.end())
        throw std::invalid_argument("raw NUL in Mochi runtime JSON");
    const auto config = nlohmann::json::parse(config_bytes);
    const mochi::Profile profile{dimension(config, "height"), dimension(config, "width"),
                                 dimension(config, "frames")};
    profile.validate();
    const auto tokenizer_bytes = require_section(context.reader, "tokenizer.json");
    mochi::T5Tokenizer tokenizer(tokenizer_bytes.data(), tokenizer_bytes.size(), 32128);

    auto& backend = context.backend;
    mochi::ModuleLoader loader = [&backend, reader = context.reader](const std::string& name) {
        const auto plan = require_section(reader, name);
        auto module = backend.create_module(plan.data(), plan.size(), ModuleCreateOptions{});
        if (!module || !module->ok())
            throw std::runtime_error("Mochi could not deserialize " + name);
        module->set_timing_label("mochi." + name);
        return module;
    };
    return new mochi::Pipeline(std::move(loader), std::move(tokenizer), profile);
}
