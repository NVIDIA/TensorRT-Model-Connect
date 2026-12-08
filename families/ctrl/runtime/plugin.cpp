/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/ctrl/runtime/engine_contract.h"
#include "families/ctrl/runtime/model.h"
#include "families/ctrl/runtime/runtime_config.h"
#include "trtmc/bundle.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace trtmc::ctrl {
namespace {

std::vector<char> require_section(const BundleReader& bundle, std::string_view name) {
    const auto* section = bundle.find_section(name);
    if (section == nullptr || section->length == 0)
        throw std::runtime_error("CTRL bundle section is missing or empty: " + std::string(name));
    return bundle.read_section(name);
}

} // namespace

ITask* create(const FamilyContext& context) {
    if (std::string(context.backend.name()) != "trt")
        throw std::runtime_error("CTRL requires the TensorRT backend");
    const auto metadata = require_section(context.reader, "runtime.json");
    const auto config = parse_runtime_config(std::string_view(metadata.data(), metadata.size()));
    const auto plan = require_section(context.reader, "engine.plan");
    auto modules = context.backend.create_dual_profile_modules(plan.data(), plan.size(), {});
    if (modules.prefill == nullptr || !modules.prefill->ok() || modules.decode == nullptr ||
        !modules.decode->ok()) {
        throw std::runtime_error("CTRL engine did not create prefill and decode contexts");
    }
    const EngineShape shape{config.vocab_size, config.num_layers, config.num_heads, config.head_dim,
                            config.max_cache_length};
    validate_engine(shape, *modules.prefill, config.max_cache_length);
    validate_engine(shape, *modules.decode, 1);
    auto cache = std::make_unique<KvCache>(config.num_layers, config.num_heads, config.head_dim,
                                           config.max_cache_length, modules.decode->stream());
    if (!cache->ok())
        throw std::runtime_error("CTRL KV cache allocation failed");
    cache->bind(*modules.prefill);
    cache->bind(*modules.decode);
    const auto tokenizer_json = require_section(context.reader, "tokenizer.json");
    auto tokenizer =
        std::make_unique<Tokenizer>(std::string_view(tokenizer_json.data(), tokenizer_json.size()));
    // As the builder requires: every id the engine can produce has a token.
    if (tokenizer->vocab_size() != config.vocab_size)
        throw std::runtime_error("CTRL tokenizer vocabulary differs from the model's");
    return new CtrlModel(std::move(modules.prefill), std::move(modules.decode), std::move(cache),
                         std::move(tokenizer),
                         ModelConfig{config.vocab_size, config.eos_token_ids});
}

} // namespace trtmc::ctrl

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("ctrl does not support --kv-cache-size");
    if (context.reader.info().task != trtmc::internal::ITextContinuation::kTask)
        throw std::invalid_argument("ctrl bundles serve only text_continuation");
    return trtmc::ctrl::create(context);
}
