/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/rfd4_proteina/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <nlohmann/json.hpp>
#include <stdexcept>

namespace trtmc::rfd4_proteina {
namespace {

std::vector<char> section(const BundleReader& reader, const char* name) {
    const auto* entry = reader.find_section(name);
    if (!entry || entry->length == 0)
        throw std::runtime_error(std::string("rfd4_proteina missing bundle section: ") + name);
    return reader.read_section(name);
}

} // namespace
} // namespace trtmc::rfd4_proteina

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("rfd4_proteina does not support --kv-cache-size");
    if (context.reader.info().task != trtmc::internal::IMolecularDocumentToStructure::kTask)
        throw std::invalid_argument("rfd4_proteina bundle declares an unsupported task");
    const auto raw = trtmc::rfd4_proteina::section(context.reader, "runtime.json");
    const auto config = nlohmann::json::parse(raw.begin(), raw.end());
    if (config.at("latent_dim").get<std::int32_t>() != 32)
        throw std::invalid_argument("rfd4_proteina bundle has invalid latent width");
    trtmc::rfd4_proteina::RuntimeConfig runtime{
        config.at("max_sequence_length").get<std::int32_t>(),
        config.at("residue_names").get<std::vector<std::string>>(),
        config.at("atom_names").get<std::vector<std::vector<std::string>>>()};
    const auto plan = trtmc::rfd4_proteina::section(context.reader, "model.plan");
    auto engine =
        context.backend.create_module(plan.data(), plan.size(), trtmc::ModuleCreateOptions{});
    return new trtmc::rfd4_proteina::Pipeline(std::move(engine), runtime);
}
