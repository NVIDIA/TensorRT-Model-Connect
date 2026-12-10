/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/kolors/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <nlohmann/json.hpp>
#include <stdexcept>

namespace trtmc::kolors {
namespace {

void require_section(const BundleReader& reader, const char* name) {
    const auto* entry = reader.find_section(name);
    if (!entry || entry->length == 0)
        throw std::runtime_error(std::string("kolors missing bundle section: ") + name);
}

} // namespace
} // namespace trtmc::kolors

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("kolors does not support --kv-cache-size");
    if (context.reader.info().task != trtmc::internal::ITextToTokenFeatures::kTask)
        throw std::invalid_argument("kolors bundle declares an unsupported task");
    trtmc::kolors::require_section(context.reader, "runtime.json");
    const auto raw = context.reader.read_section("runtime.json");
    const auto config = nlohmann::json::parse(raw.begin(), raw.end());
    trtmc::kolors::RuntimeConfig runtime{config.at("hidden_size").get<std::int32_t>(),
                                         config.at("vocab_size").get<std::int32_t>(),
                                         config.at("max_sequence_length").get<std::int32_t>()};
    trtmc::kolors::require_section(context.reader, "model.plan");
    auto create_engine = [reader = context.reader, &backend = context.backend] {
        const auto plan = reader.read_section("model.plan");
        return backend.create_module(plan.data(), plan.size(), trtmc::ModuleCreateOptions{});
    };
    return new trtmc::kolors::Pipeline(std::move(create_engine), runtime);
}
