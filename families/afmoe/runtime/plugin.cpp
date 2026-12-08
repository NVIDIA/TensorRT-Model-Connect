/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/afmoe/runtime/kv_cache.h"
#include "families/afmoe/runtime/pipeline.h"
#include "families/afmoe/runtime/tensor_names.h"
#include "families/afmoe/runtime/tokenizer.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace trtmc::afmoe {
namespace {

struct RuntimeConfig {
    std::int32_t vocab;
    std::int32_t layers;
    std::int32_t kv_width;
    std::int32_t context;
    std::int32_t chunk;
    std::vector<std::int32_t> eos;
};

std::vector<char> require_section(const BundleReader& bundle, std::string_view name) {
    const auto* section = bundle.find_section(name);
    if (section == nullptr || section->length == 0)
        throw std::runtime_error("AFMoE bundle section is missing or empty: " + std::string(name));
    return bundle.read_section(name);
}

std::int32_t integer(const nlohmann::json& value, std::int32_t min, std::int32_t max,
                     const char* name) {
    if (!value.is_number_integer() || value < min || value > max ||
        (value.is_number_unsigned() &&
         value.get<std::uint64_t>() > static_cast<std::uint64_t>(max)))
        throw std::runtime_error(std::string("Invalid AFMoE runtime field: ") + name);
    return value.get<std::int32_t>();
}

RuntimeConfig parse_config(const BundleReader& bundle) {
    const auto data = require_section(bundle, "runtime.json");
    std::unordered_set<std::string> keys;
    const auto check_keys = [&](int, nlohmann::json::parse_event_t event, nlohmann::json& parsed) {
        if (event == nlohmann::json::parse_event_t::key &&
            !keys.insert(parsed.get<std::string>()).second)
            throw std::runtime_error("Duplicate key in AFMoE runtime.json");
        return true;
    };
    const auto json = nlohmann::json::parse(data.begin(), data.end(), check_keys);
    if (!json.is_object() || json.size() != 7)
        throw std::runtime_error("Invalid AFMoE runtime.json field set");
    const auto get = [&](const char* name, std::int32_t min, std::int32_t max) {
        return integer(json.at(name), min, max, name);
    };
    const auto vocab = get("vocab_size", 1, 1 << 20);
    const auto heads = get("num_key_value_heads", 1, 256);
    const auto dim = get("head_dim", 2, 256);
    const auto context = get("max_cache_length", 1, 4096);
    if (dim % 2 != 0)
        throw std::runtime_error("Invalid AFMoE runtime head_dim");
    const auto& eos = json.at("eos_token_ids");
    if (!eos.is_array() || eos.empty() || eos.size() > static_cast<std::size_t>(vocab))
        throw std::runtime_error("Invalid AFMoE runtime eos_token_ids");
    RuntimeConfig config{
        vocab,
        get("num_hidden_layers", 1, 128),
        heads * dim,
        context,
        get("prefill_chunk_rows", 1, std::min(context, 32)),
        {},
    };
    for (const auto& item : eos)
        config.eos.push_back(integer(item, 0, vocab - 1, "eos_token_ids"));
    const std::unordered_set<std::int32_t> unique(config.eos.begin(), config.eos.end());
    if (unique.size() != config.eos.size())
        throw std::runtime_error("Repeated ID in AFMoE runtime eos_token_ids");
    return config;
}

void validate_engine(const ITrtModule& module, const RuntimeConfig& config, std::int32_t max_rows) {
    const auto module_input = module.input_info();
    const auto module_output = module.output_info();
    if (module_input.size() != static_cast<std::size_t>(3 + 2 * config.layers) ||
        module_output.size() != static_cast<std::size_t>(1 + 2 * config.layers))
        throw std::runtime_error("Unexpected AFMoE engine tensor count");
    const auto check = [&](const std::string& name, DType dtype,
                           const std::vector<std::int64_t>& shape, bool input) {
        if (!(input ? module.has_input(name) : module.has_output(name)) ||
            module.tensor_dtype(name) != dtype || module.tensor_shape(name) != shape)
            throw std::runtime_error("AFMoE engine tensor does not match runtime.json: " + name);
    };
    const auto profile = module.profile_idx();
    for (const auto& name : {"token_id", "position_id", "attention_mask"}) {
        const auto rank = std::string_view(name) == "attention_mask" ? 2 : 1;
        const auto type = rank == 2 ? DType::kFloat32 : DType::kInt32;
        if (!module.has_input(name) || module.tensor_dtype(name) != type ||
            module.input_rank(name) != rank)
            throw std::runtime_error(std::string("AFMoE engine input mismatch: ") + name);
        for (const auto selector : {ProfileShapeSelector::kMin, ProfileShapeSelector::kMax}) {
            const std::int64_t rows = selector == ProfileShapeSelector::kMin ? 1 : max_rows;
            const auto expected = rank == 2 ? std::vector<std::int64_t>{rows, config.context + rows}
                                            : std::vector<std::int64_t>{rows};
            if (module.input_profile_shape(name, profile, selector) != expected)
                throw std::runtime_error(std::string("AFMoE engine profile mismatch: ") + name);
        }
    }
    check("logits", DType::kFloat32, {1, config.vocab}, false);
    for (std::int32_t layer = 0; layer < config.layers; ++layer) {
        for (const auto* name : {"cache_k", "cache_v"})
            check(layer_tensor_name(name, layer), DType::kBFloat16,
                  {config.context, config.kv_width}, true);
        for (const auto* name : {"present_k", "present_v"}) {
            const auto tensor = layer_tensor_name(name, layer);
            const auto shape = module.tensor_shape(tensor);
            if (!module.has_output(tensor) || module.tensor_dtype(tensor) != DType::kBFloat16 ||
                shape.size() != 2 || shape[1] != config.kv_width ||
                (shape[0] != -1 && (shape[0] < 1 || shape[0] > max_rows)))
                throw std::runtime_error("AFMoE engine output mismatch: " + tensor);
        }
    }
}

} // namespace

ITask* create(const FamilyContext& context) {
    const auto config = parse_config(context.reader);
    const auto tokenizer_json = require_section(context.reader, "tokenizer.json");
    auto tokenizer = Tokenizer::create({tokenizer_json.data(), tokenizer_json.size()});
    if (tokenizer->max_id() >= config.vocab)
        throw std::runtime_error("AFMoE tokenizer ID exceeds the embedding dimension");
    if (std::any_of(config.eos.begin(), config.eos.end(),
                    [&](std::int32_t id) { return id > tokenizer->max_id(); }))
        throw std::runtime_error("AFMoE EOS ID is outside the tokenizer vocabulary");
    const auto plan = require_section(context.reader, "engine.plan");
    auto modules = context.backend.create_dual_profile_modules(plan.data(), plan.size(), {});
    if (!modules.prefill || !modules.prefill->ok() || !modules.decode || !modules.decode->ok())
        throw std::runtime_error("AFMoE engine did not create prefill and decode contexts");
    validate_engine(*modules.prefill, config, config.chunk);
    validate_engine(*modules.decode, config, 1);
    if (modules.prefill->stream() != modules.decode->stream())
        throw std::runtime_error("AFMoE KV cache requires a shared execution stream");
    modules.prefill->set_timing_label("AFMoE prefill");
    modules.decode->set_timing_label("AFMoE decode");
    auto cache = std::make_unique<KvCache>(config.layers, config.context, config.kv_width,
                                           modules.decode->stream(), DType::kBFloat16);
    PipelineConfig pipeline{config.vocab, config.layers, config.chunk, config.eos};
    return new Pipeline(std::move(modules.prefill), std::move(modules.decode), std::move(cache),
                        std::move(tokenizer), std::move(pipeline));
}

} // namespace trtmc::afmoe

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("afmoe does not support --kv-cache-size");
    return trtmc::afmoe::create(context);
}
