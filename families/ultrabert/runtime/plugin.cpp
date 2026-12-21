/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/ultrabert/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <nlohmann/json.hpp>
#include <stdexcept>

namespace trtmc::ultrabert {
namespace {

std::vector<char> section(const BundleReader& reader, const char* name) {
    const auto* entry = reader.find_section(name);
    if (!entry || entry->length == 0)
        throw std::runtime_error(std::string("ultrabert missing bundle section: ") + name);
    return reader.read_section(name);
}

} // namespace
} // namespace trtmc::ultrabert

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("ultrabert does not support --kv-cache-size");
    if (context.reader.info().task != trtmc::internal::ITextToTokenFeatures::kTask)
        throw std::invalid_argument("ultrabert bundle declares an unsupported task");
    const auto raw = trtmc::ultrabert::section(context.reader, "runtime.json");
    const auto config = nlohmann::json::parse(raw.begin(), raw.end());
    trtmc::ultrabert::RuntimeConfig runtime{config.at("hidden_size").get<std::int32_t>(),
                                            config.at("vocab_size").get<std::int32_t>(),
                                            config.at("max_sequence_length").get<std::int32_t>()};
    const auto plan = trtmc::ultrabert::section(context.reader, "model.plan");
    auto engine =
        context.backend.create_module(plan.data(), plan.size(), trtmc::ModuleCreateOptions{});
    return new trtmc::ultrabert::Pipeline(std::move(engine), runtime);
}
