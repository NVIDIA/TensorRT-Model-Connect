/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/glm4_moe/runtime/model.h"
#include "families/glm4_moe/runtime/unique_json.h"
#include "trtmc/bundle.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <cstdint>
#include <limits>
#include <nlohmann/json.hpp>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace trtmc::glm4_moe {
namespace {

struct RuntimeConfig {
    std::int32_t vocab_size;
    std::int32_t hidden_size;
    std::int32_t num_layers;
    std::int32_t num_kv_heads;
    std::int32_t head_dim;
    std::int32_t max_cache_length;
    std::vector<std::int32_t> eos_token_ids;
};

const std::set<std::string> kRuntimeFields{
    "vocab_size", "hidden_size",      "num_hidden_layers", "num_key_value_heads",
    "head_dim",   "max_cache_length", "eos_token_ids",
};

std::vector<char> require_section(const BundleReader& bundle, std::string_view name) {
    const auto* section = bundle.find_section(name);
    if (section == nullptr || section->length == 0)
        throw std::runtime_error("GLM-4 MoE bundle section is missing or empty: " +
                                 std::string(name));
    return bundle.read_section(name);
}

std::int32_t checked_id(const nlohmann::json& value, std::int32_t min, std::int32_t max) {
    if (!value.is_number_integer() ||
        (!value.is_number_unsigned() && value.get<std::int64_t>() < min))
        throw std::runtime_error("GLM-4 MoE runtime.json integer is outside its valid range");
    const auto number = value.get<std::uint64_t>();
    if (number < static_cast<std::uint64_t>(min) || number > static_cast<std::uint64_t>(max))
        throw std::runtime_error("GLM-4 MoE runtime.json integer is outside its valid range");
    return static_cast<std::int32_t>(number);
}

std::int32_t positive(const nlohmann::json& json, const char* name) {
    return checked_id(json.at(name), 1, INT32_MAX);
}

RuntimeConfig parse_runtime_config(const BundleReader& bundle) {
    const auto text = require_section(bundle, "runtime.json");
    nlohmann::json json;
    try {
        json = parse_unique_json(std::string_view(text.data(), text.size()));
    } catch (const std::exception& error) {
        throw std::runtime_error(std::string("GLM-4 MoE runtime.json is invalid JSON: ") +
                                 error.what());
    }
    if (!json.is_object())
        throw std::runtime_error("GLM-4 MoE runtime.json must be an object");
    std::set<std::string> fields;
    for (const auto& item : json.items())
        fields.insert(item.key());
    if (fields != kRuntimeFields)
        throw std::runtime_error("GLM-4 MoE runtime.json has an unexpected field set");
    RuntimeConfig config{
        positive(json, "vocab_size"),
        positive(json, "hidden_size"),
        positive(json, "num_hidden_layers"),
        positive(json, "num_key_value_heads"),
        positive(json, "head_dim"),
        positive(json, "max_cache_length"),
        {},
    };
    const auto& eos_ids = json.at("eos_token_ids");
    if (!eos_ids.is_array() || eos_ids.empty() ||
        eos_ids.size() > static_cast<std::size_t>(config.vocab_size))
        throw std::runtime_error("GLM-4 MoE runtime.json EOS token IDs must be a nonempty array");
    std::set<std::int32_t> seen_eos;
    for (const auto& id : eos_ids) {
        const auto parsed = checked_id(id, 0, config.vocab_size - 1);
        if (!seen_eos.insert(parsed).second)
            throw std::runtime_error("GLM-4 MoE runtime.json EOS token IDs must be distinct");
        config.eos_token_ids.push_back(parsed);
    }
    return config;
}

std::set<std::string> tensor_names(const std::vector<TensorInfo>& tensors) {
    std::set<std::string> result;
    for (const auto& tensor : tensors)
        result.insert(tensor.name);
    return result;
}

void validate_layer_module(const RuntimeConfig& config, std::int32_t layer,
                           const ITrtModule& module) {
    const std::set<std::string> expected_inputs{"hidden", "position_id", "cache_k", "cache_v"};
    const std::set<std::string> expected_outputs{"hidden_out", "present_k", "present_v"};
    if (tensor_names(module.input_info()) != expected_inputs ||
        tensor_names(module.output_info()) != expected_outputs) {
        throw std::runtime_error("GLM-4 MoE layer " + std::to_string(layer) +
                                 " engine tensor inventory is not exact");
    }
    const std::vector<int64_t> hidden_shape{1, config.hidden_size};
    if (module.tensor_dtype("hidden") != DType::kBFloat16 ||
        module.tensor_shape("hidden") != hidden_shape ||
        module.tensor_dtype("hidden_out") != DType::kBFloat16 ||
        module.tensor_shape("hidden_out") != hidden_shape ||
        module.tensor_dtype("position_id") != DType::kInt32 ||
        module.tensor_shape("position_id") != std::vector<int64_t>{1}) {
        throw std::runtime_error("GLM-4 MoE layer " + std::to_string(layer) +
                                 " engine hidden or position_id contract mismatch");
    }
}

void validate_head_module(const RuntimeConfig& config, const ITrtModule& module) {
    const std::set<std::string> expected_inputs{"hidden"};
    const std::set<std::string> expected_outputs{"logits"};
    if (tensor_names(module.input_info()) != expected_inputs ||
        tensor_names(module.output_info()) != expected_outputs) {
        throw std::runtime_error("GLM-4 MoE head engine tensor inventory is not exact");
    }
    if (module.tensor_dtype("hidden") != DType::kBFloat16 ||
        module.tensor_shape("hidden") != std::vector<int64_t>{1, config.hidden_size} ||
        module.tensor_dtype("logits") != DType::kFloat32 ||
        module.tensor_shape("logits") != std::vector<int64_t>{1, config.vocab_size}) {
        throw std::runtime_error("GLM-4 MoE head engine I/O contract mismatch");
    }
}

} // namespace

ITask* create(const FamilyContext& context) {
    if (std::string(context.backend.name()) != "trt")
        throw std::runtime_error("GLM-4 MoE requires the TensorRT backend");
    const auto config = parse_runtime_config(context.reader);

    const std::size_t section_count = context.reader.info().sections.size();
    if (static_cast<std::size_t>(config.num_layers) > section_count)
        throw std::runtime_error(
            "GLM-4 MoE runtime.json num_hidden_layers exceeds bundle sections");
    for (std::int32_t layer = 0; layer < config.num_layers; ++layer) {
        const auto name = "layer." + std::to_string(layer) + ".plan";
        const auto* sec = context.reader.find_section(name);
        if (sec == nullptr || sec->length == 0)
            throw std::runtime_error("GLM-4 MoE bundle section is missing or empty: " + name);
    }
    const auto* head_sec = context.reader.find_section("head.plan");
    if (head_sec == nullptr || head_sec->length == 0)
        throw std::runtime_error("GLM-4 MoE bundle section is missing or empty: head.plan");

    const std::uint64_t vocab_u64 = static_cast<std::uint64_t>(config.vocab_size);
    const std::uint64_t hidden_u64 = static_cast<std::uint64_t>(config.hidden_size);
    if (vocab_u64 > std::numeric_limits<std::uint64_t>::max() / 2ULL / hidden_u64)
        throw std::runtime_error("GLM-4 MoE embedding byte size overflows uint64");
    const std::uint64_t expected_embed_bytes = vocab_u64 * hidden_u64 * 2ULL;
    const auto* embed_section = context.reader.find_section("embed_tokens.bin");
    if (embed_section == nullptr || embed_section->length != expected_embed_bytes) {
        throw std::runtime_error("GLM-4 MoE bundle embed_tokens.bin is missing or wrong size");
    }

    const std::int64_t i64_max = std::numeric_limits<std::int64_t>::max();
    const std::int64_t kv_heads = config.num_kv_heads;
    const std::int64_t cache_len = config.max_cache_length;
    const std::int64_t head_dim = config.head_dim;
    const std::int64_t layer_pair_count = 2LL * static_cast<std::int64_t>(config.num_layers);
    if (kv_heads > i64_max / cache_len || kv_heads * cache_len > i64_max / head_dim ||
        kv_heads * cache_len * head_dim > i64_max / 2 ||
        kv_heads * cache_len * head_dim * 2 > i64_max / layer_pair_count) {
        throw std::runtime_error("GLM-4 MoE KV cache byte size overflows int64");
    }

    const auto tokenizer_json = require_section(context.reader, "tokenizer.json");
    auto tokenizer =
        std::make_unique<Tokenizer>(std::string_view(tokenizer_json.data(), tokenizer_json.size()));
    if (tokenizer->vocab_size() > config.vocab_size)
        throw std::runtime_error("GLM-4 MoE tokenizer has IDs outside the model vocabulary");
    for (const auto id : config.eos_token_ids) {
        if (id >= tokenizer->vocab_size())
            throw std::runtime_error("GLM-4 MoE EOS token is outside the tokenizer vocabulary");
    }

    OwnedStream stream;
    ModuleCreateOptions options;
    options.stream = stream.get();

    auto cache = std::make_unique<KvCache>(config.num_layers, config.num_kv_heads, config.head_dim,
                                           config.max_cache_length, DType::kBFloat16, stream.get());
    if (!cache->ok())
        throw std::runtime_error("GLM-4 MoE KV cache allocation failed");

    // TensorRT plans are executable artifacts; TRTMC bundles are a trusted local-build boundary.
    std::vector<std::unique_ptr<ITrtModule>> layers;
    layers.reserve(static_cast<std::size_t>(config.num_layers));
    for (std::int32_t layer = 0; layer < config.num_layers; ++layer) {
        const auto name = "layer." + std::to_string(layer) + ".plan";
        auto mod = [&] {
            const auto plan = require_section(context.reader, name);
            return context.backend.create_module(plan.data(), plan.size(), options);
        }();
        if (!mod || !mod->ok())
            throw std::runtime_error("GLM-4 MoE failed to load " + name);
        validate_layer_module(config, layer, *mod);
        cache->bind_layer(layer, *mod);
        layers.push_back(std::move(mod));
    }

    auto head = [&] {
        const auto plan = require_section(context.reader, "head.plan");
        return context.backend.create_module(plan.data(), plan.size(), options);
    }();
    if (!head || !head->ok())
        throw std::runtime_error("GLM-4 MoE failed to load head.plan");
    validate_head_module(config, *head);

    ModelConfig model_config{config.vocab_size, config.hidden_size, config.num_layers,
                             config.eos_token_ids};
    return new Glm4MoeModel(std::move(stream), context.reader, std::move(layers), std::move(head),
                            std::move(cache), std::move(tokenizer), std::move(model_config));
}

} // namespace trtmc::glm4_moe

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("glm4_moe does not support --kv-cache-size");
    if (context.reader.info().task != trtmc::internal::ITextContinuation::kTask)
        throw std::invalid_argument("glm4_moe bundles serve only text_continuation");
    return trtmc::glm4_moe::create(context);
}
