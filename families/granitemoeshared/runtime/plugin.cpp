/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/granitemoeshared/runtime/kv_cache.h"
#include "families/granitemoeshared/runtime/pipeline.h"
#include "families/granitemoeshared/runtime/tensor_names.h"
#include "families/granitemoeshared/runtime/tokenizer.h"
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

namespace trtmc::granitemoeshared {
namespace {

std::vector<char> require_section(const BundleReader& bundle, std::string_view name) {
    const auto* section = bundle.find_section(name);
    if (section == nullptr || section->length == 0)
        throw std::runtime_error("GraniteMoEShared bundle is missing " + std::string(name));
    return bundle.read_section(name);
}

std::int32_t bounded_integer(const nlohmann::json& value, std::int32_t minimum,
                             std::int32_t maximum, const char* name) {
    if (!value.is_number_unsigned() ||
        value.get<std::uint64_t>() < static_cast<std::uint64_t>(minimum) ||
        value.get<std::uint64_t>() > static_cast<std::uint64_t>(maximum))
        throw std::runtime_error(std::string("GraniteMoEShared runtime.json has an invalid ") +
                                 name);
    return value.get<std::int32_t>();
}

void require_contract(const ITrtModule& module, std::int32_t cache_length, std::int32_t head_width,
                      std::int32_t rows, std::int32_t layers, std::int32_t vocab, DType dtype) {
    for (const std::string name : {"token_id", "position_id"}) {
        if (module.tensor_dtype(name) != DType::kInt32 ||
            module.input_profile_shape(name, module.profile_idx(), ProfileShapeSelector::kMax) !=
                std::vector<std::int64_t>{rows})
            throw std::runtime_error("GraniteMoEShared engine has invalid " + name);
    }
    if (module.tensor_dtype("attention_mask") != DType::kFloat32 ||
        module.input_profile_shape("attention_mask", module.profile_idx(),
                                   ProfileShapeSelector::kMax) !=
            std::vector<std::int64_t>{rows, cache_length + rows} ||
        !module.has_output("logits") || module.tensor_dtype("logits") != DType::kFloat32 ||
        module.tensor_shape("logits") != std::vector<std::int64_t>{1, vocab})
        throw std::runtime_error("GraniteMoEShared engine has invalid attention mask or logits");
    for (std::int32_t layer = 0; layer < layers; ++layer) {
        for (const auto* kind : {"cache_k", "cache_v", "present_k", "present_v"}) {
            const auto name = layer_tensor_name(kind, layer);
            const auto& shape = module.tensor_shape(name);
            const auto first = std::string_view(kind).substr(0, 5) == "cache" ? cache_length : rows;
            if (shape.size() != 2 || (shape[0] != first && shape[0] != -1) ||
                shape[1] != head_width || module.tensor_dtype(name) != dtype)
                throw std::runtime_error("GraniteMoEShared engine has invalid " + name);
        }
    }
}

} // namespace

ITask* create(const FamilyContext& context) {
    const auto data = require_section(context.reader, "runtime.json");
    if (std::find(data.begin(), data.end(), '\0') != data.end())
        throw std::runtime_error("GraniteMoEShared runtime.json contains a raw NUL");
    std::vector<std::unordered_set<std::string>> keys;
    const auto unique = [&](int, nlohmann::json::parse_event_t event, nlohmann::json& node) {
        if (event == nlohmann::json::parse_event_t::object_start)
            keys.emplace_back();
        else if (event == nlohmann::json::parse_event_t::object_end)
            keys.pop_back();
        else if (event == nlohmann::json::parse_event_t::key &&
                 !keys.back().insert(node.get<std::string>()).second)
            throw std::runtime_error("GraniteMoEShared runtime.json contains a duplicate key");
        return true;
    };
    const auto metadata = nlohmann::json::parse(data.begin(), data.end(), unique);
    if (!metadata.is_object() || metadata.size() != 8)
        throw std::runtime_error("GraniteMoEShared runtime.json has an unexpected field set");
    const auto get = [&](const char* name, std::int32_t limit) {
        return bounded_integer(metadata.at(name), 1, limit, name);
    };
    PipelineConfig pipeline;
    pipeline.vocab_size = get("vocab_size", 1048576);
    pipeline.num_layers = get("num_hidden_layers", 256);
    const auto length = get("max_cache_length", 131072);
    pipeline.prefill_chunk_rows = get("prefill_chunk_rows", std::min(length, 128));
    const auto heads = get("num_key_value_heads", 1024);
    const auto head_dim = get("head_dim", 65536);
    if (head_dim % 2 != 0 || heads > 65536 / head_dim)
        throw std::runtime_error("GraniteMoEShared runtime.json has invalid attention dimensions");
    // The weight precision only; both builds keep FP32 cache and logits tensors.
    const auto precision = metadata.at("precision");
    if (precision != "bf16" && precision != "fp32")
        throw std::runtime_error("GraniteMoEShared runtime.json has invalid precision");
    constexpr auto dtype = DType::kFloat32;
    const auto& eos_ids = metadata.at("eos_token_ids");
    if (!eos_ids.is_array() || eos_ids.empty())
        throw std::runtime_error("GraniteMoEShared runtime.json needs EOS token ids");
    std::unordered_set<std::int32_t> seen;
    for (const auto& eos : eos_ids) {
        const auto id = bounded_integer(eos, 0, pipeline.vocab_size - 1, "eos_token_ids");
        if (!seen.insert(id).second)
            throw std::runtime_error("GraniteMoEShared runtime.json repeats an EOS token id");
        pipeline.eos_token_ids.push_back(id);
    }

    const auto tokenizer_json = require_section(context.reader, "tokenizer.json");
    auto tokenizer = Tokenizer::create({tokenizer_json.data(), tokenizer_json.size()});
    if (tokenizer->max_id() >= pipeline.vocab_size)
        throw std::runtime_error("GraniteMoEShared tokenizer id exceeds the embedding vocabulary");

    BackendDualProfileModules modules;
    {
        const auto plan = require_section(context.reader, "engine.plan");
        modules = context.backend.create_dual_profile_modules(plan.data(), plan.size(), {});
    }
    if (!modules.prefill || !modules.prefill->ok() || !modules.decode || !modules.decode->ok())
        throw std::runtime_error("GraniteMoEShared requires valid prefill and decode contexts");
    modules.prefill->set_timing_label("granitemoeshared prefill");
    modules.decode->set_timing_label("granitemoeshared decode");
    const auto kv_width = heads * head_dim;
    require_contract(*modules.prefill, length, kv_width, pipeline.prefill_chunk_rows,
                     pipeline.num_layers, pipeline.vocab_size, dtype);
    require_contract(*modules.decode, length, kv_width, 1, pipeline.num_layers, pipeline.vocab_size,
                     dtype);
    auto cache = std::make_unique<KvCache>(pipeline.num_layers, length, kv_width,
                                           modules.decode->stream(), dtype);
    return new Pipeline(std::move(modules.prefill), std::move(modules.decode), std::move(cache),
                        std::move(tokenizer), std::move(pipeline));
}

} // namespace trtmc::granitemoeshared

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("granitemoeshared does not support --kv-cache-size");
    return trtmc::granitemoeshared::create(context);
}
