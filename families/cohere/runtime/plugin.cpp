/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/cohere/runtime/model.h"
#include "trtmc/bundle.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <cstdint>
#include <nlohmann/json.hpp>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace trtmc::cohere {
namespace {

struct RuntimeConfig {
    std::int32_t vocab_size;
    std::int32_t num_layers;
    std::int32_t num_kv_heads;
    std::int32_t head_dim;
    std::int32_t max_cache_length;
    std::int32_t prefill_chunk_tokens;
    std::int32_t bos_token_id;
    std::vector<std::int32_t> eos_token_ids;
};

const std::set<std::string> kRuntimeFields{
    "vocab_size",       "num_hidden_layers",    "num_key_value_heads", "head_dim",
    "max_cache_length", "prefill_chunk_tokens", "bos_token_id",        "eos_token_ids",
};

std::vector<char> require_section(const BundleReader& bundle, std::string_view name) {
    const auto* section = bundle.find_section(name);
    if (section == nullptr || section->length == 0)
        throw std::runtime_error("Cohere bundle section is missing or empty: " + std::string(name));
    return bundle.read_section(name);
}

std::int32_t checked_id(const nlohmann::json& value, std::int32_t min, std::int32_t max) {
    if (!value.is_number_integer() ||
        (!value.is_number_unsigned() && value.get<std::int64_t>() < min))
        throw std::runtime_error("Cohere runtime.json integer is outside its valid range");
    const auto number = value.get<std::uint64_t>();
    if (number < static_cast<std::uint64_t>(min) || number > static_cast<std::uint64_t>(max))
        throw std::runtime_error("Cohere runtime.json integer is outside its valid range");
    return static_cast<std::int32_t>(number);
}

std::int32_t positive(const nlohmann::json& json, const char* name) {
    return checked_id(json.at(name), 1, INT32_MAX);
}

RuntimeConfig parse_runtime_config(const BundleReader& bundle) {
    const auto text = require_section(bundle, "runtime.json");
    nlohmann::json json;
    try {
        json = nlohmann::json::parse(text.begin(), text.end());
    } catch (const nlohmann::json::exception& error) {
        throw std::runtime_error(std::string("Cohere runtime.json is not JSON: ") + error.what());
    }
    if (!json.is_object())
        throw std::runtime_error("Cohere runtime.json must be an object");
    std::set<std::string> fields;
    for (const auto& item : json.items())
        fields.insert(item.key());
    if (fields != kRuntimeFields)
        throw std::runtime_error("Cohere runtime.json has an unexpected field set");
    RuntimeConfig config{
        positive(json, "vocab_size"),
        positive(json, "num_hidden_layers"),
        positive(json, "num_key_value_heads"),
        positive(json, "head_dim"),
        positive(json, "max_cache_length"),
        positive(json, "prefill_chunk_tokens"),
        0,
        {},
    };
    config.bos_token_id = checked_id(json.at("bos_token_id"), 0, config.vocab_size - 1);
    const auto& eos_ids = json.at("eos_token_ids");
    if (!eos_ids.is_array() || eos_ids.empty() ||
        eos_ids.size() > static_cast<std::size_t>(config.vocab_size))
        throw std::runtime_error("Cohere runtime.json EOS token IDs must be a nonempty array");
    for (const auto& id : eos_ids)
        config.eos_token_ids.push_back(checked_id(id, 0, config.vocab_size - 1));
    if (config.prefill_chunk_tokens > config.max_cache_length)
        throw std::runtime_error("Cohere runtime.json has an invalid generation contract");
    return config;
}

std::set<std::string> names(const std::vector<TensorInfo>& tensors) {
    std::set<std::string> result;
    for (const auto& tensor : tensors)
        result.insert(tensor.name);
    return result;
}

void validate_engine(const RuntimeConfig& config, const ITrtModule& module,
                     std::int64_t max_tokens) {
    const auto input_info = module.input_info();
    const auto output_info = module.output_info();
    const auto layer_tensors = 2 * static_cast<std::size_t>(config.num_layers);
    if (input_info.size() != 5 + layer_tensors || output_info.size() != 1 + layer_tensors)
        throw std::runtime_error("Cohere engine tensor count differs from the runtime config");
    std::set<std::string> inputs{"token_id", "position_id", "cache_write_indices",
                                 "key_value_lengths", "key_positions"};
    std::set<std::string> outputs{"logits"};
    for (std::int32_t layer = 0; layer < config.num_layers; ++layer) {
        const auto suffix = "_" + std::to_string(layer);
        inputs.insert({"cache_k" + suffix, "cache_v" + suffix});
        outputs.insert({"present_k" + suffix, "present_v" + suffix});
    }
    if (names(input_info) != inputs || names(output_info) != outputs)
        throw std::runtime_error("Cohere engine tensor inventory is not exact");
    if (module.optimization_profile_count() != 2)
        throw std::runtime_error("Cohere engine must have prefill and decode profiles");
    if (module.tensor_dtype("logits") != DType::kFloat32 ||
        module.tensor_shape("logits") != std::vector<int64_t>{1, config.vocab_size})
        throw std::runtime_error("Cohere engine logits must be FP32 [1, vocab_size]");
    const std::pair<const char*, std::int64_t> dynamic_inputs[] = {
        {"token_id", max_tokens},
        {"position_id", max_tokens},
        {"key_positions", config.max_cache_length}};
    for (const auto& [name, max_length] : dynamic_inputs) {
        if (module.tensor_dtype(name) != DType::kInt32 ||
            module.input_profile_shape(name, module.profile_idx(), ProfileShapeSelector::kMin) !=
                std::vector<int64_t>{1} ||
            module.input_profile_shape(name, module.profile_idx(), ProfileShapeSelector::kMax) !=
                std::vector<int64_t>{max_length}) {
            throw std::runtime_error(std::string("Cohere engine profile mismatch for '") + name +
                                     "'");
        }
    }
    for (const char* name : {"cache_write_indices", "key_value_lengths"}) {
        if (module.tensor_dtype(name) != DType::kInt32 ||
            module.tensor_shape(name) != std::vector<int64_t>{1})
            throw std::runtime_error(std::string("Cohere engine scalar input mismatch for '") +
                                     name + "'");
    }
}

} // namespace

ITask* create(const FamilyContext& context) {
    if (std::string(context.backend.name()) != "trt")
        throw std::runtime_error("Cohere requires the TensorRT backend");
    const auto config = parse_runtime_config(context.reader);
    const auto tokenizer_json = require_section(context.reader, "tokenizer.json");
    auto tokenizer =
        std::make_unique<Tokenizer>(std::string_view(tokenizer_json.data(), tokenizer_json.size()));
    if (tokenizer->vocab_size() > config.vocab_size)
        throw std::runtime_error("Cohere tokenizer has IDs outside the model vocabulary");
    for (auto id : config.eos_token_ids) {
        if (id >= tokenizer->vocab_size())
            throw std::runtime_error("Cohere EOS token is outside the tokenizer vocabulary");
    }
    if (config.bos_token_id >= tokenizer->vocab_size())
        throw std::runtime_error("Cohere BOS token is outside the tokenizer vocabulary");
    auto modules = [&] {
        const auto plan = require_section(context.reader, "engine.plan");
        return context.backend.create_dual_profile_modules(plan.data(), plan.size(), {});
    }();
    if (modules.prefill == nullptr || !modules.prefill->ok() || modules.decode == nullptr ||
        !modules.decode->ok()) {
        throw std::runtime_error("Cohere engine did not create prefill and decode contexts");
    }
    validate_engine(config, *modules.prefill, config.prefill_chunk_tokens);
    validate_engine(config, *modules.decode, 1);
    auto cache = std::make_unique<KvCache>(config.num_layers, config.num_kv_heads, config.head_dim,
                                           config.max_cache_length, DType::kFloat16,
                                           modules.decode->stream());
    if (!cache->ok())
        throw std::runtime_error("Cohere KV cache allocation failed");
    cache->bind(*modules.prefill);
    cache->bind(*modules.decode);
    ModelConfig model_config{config.vocab_size, config.prefill_chunk_tokens, config.bos_token_id,
                             config.eos_token_ids};
    return new CohereModel(std::move(modules.prefill), std::move(modules.decode), std::move(cache),
                           std::move(tokenizer), std::move(model_config));
}

} // namespace trtmc::cohere

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("cohere does not support --kv-cache-size");
    if (context.reader.info().task != trtmc::internal::ITextContinuation::kTask)
        throw std::invalid_argument("cohere bundles serve only text_continuation");
    return trtmc::cohere::create(context);
}
