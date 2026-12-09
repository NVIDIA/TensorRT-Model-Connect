/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/cpmant/runtime/engine_contract.h"
#include "families/cpmant/runtime/model.h"
#include "trtmc/bundle.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <nlohmann/json.hpp>
#include <stdexcept>

namespace trtmc::cpmant {
namespace {

std::vector<char> require_section(const BundleReader& bundle, std::string_view name) {
    const auto* section = bundle.find_section(name);
    if (section == nullptr || section->length == 0)
        throw std::runtime_error("CPM-Ant bundle section is missing or empty: " +
                                 std::string(name));
    return bundle.read_section(name);
}

std::vector<std::string> read_vocabulary(const BundleReader& bundle, const RuntimeConfig& config) {
    auto data = require_section(bundle, "vocabulary.json");
    const auto array = nlohmann::json::parse(data.begin(), data.end());
    if (!array.is_array() || array.size() != static_cast<std::size_t>(config.vocab_size))
        throw std::runtime_error("CPM-Ant vocabulary size does not match the engine");
    auto words = array.get<std::vector<std::string>>();
    if (words[0] != "<pad>" || words[static_cast<std::size_t>(config.bos_token_id)] != "<s>" ||
        words[static_cast<std::size_t>(config.eos_token_id)] != "</s>")
        throw std::runtime_error("CPM-Ant vocabulary has invalid special token IDs");
    return words;
}

} // namespace

ITask* create(const FamilyContext& context) {
    if (std::string_view(context.backend.name()) != "trt")
        throw std::invalid_argument("CPM-Ant requires the TensorRT backend");
    const auto metadata = require_section(context.reader, "runtime.json");
    const auto config = parse_runtime_config(std::string_view(metadata.data(), metadata.size()));
    auto vocab = read_vocabulary(context.reader, config);
    const auto plan = require_section(context.reader, "engine.plan");
    auto modules = context.backend.create_dual_profile_modules(plan.data(), plan.size(), {});
    if (!modules.prefill || !modules.prefill->ok() || !modules.decode || !modules.decode->ok())
        throw std::runtime_error("CPM-Ant could not create both execution contexts");
    const EngineShape shape{config.vocab_size, config.num_layers, config.num_heads, config.head_dim,
                            config.max_cache_length};
    validate_engine(shape, *modules.prefill, config.max_cache_length);
    validate_engine(shape, *modules.decode, 1);
    auto cache = std::make_unique<KvCache>(config.num_layers, config.num_heads, config.head_dim,
                                           config.max_cache_length, modules.decode->stream());
    if (!cache->ok())
        throw std::runtime_error("CPM-Ant KV cache allocation failed");
    cache->bind(*modules.prefill);
    cache->bind(*modules.decode);
    return new CpmAntModel(std::move(modules.prefill), std::move(modules.decode), std::move(cache),
                           config, std::move(vocab));
}

} // namespace trtmc::cpmant

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("cpmant does not support --kv-cache-size");
    if (context.reader.info().task != trtmc::internal::ITextContinuation::kTask)
        throw std::invalid_argument("CPM-Ant bundles serve only text_continuation");
    return trtmc::cpmant::create(context);
}
