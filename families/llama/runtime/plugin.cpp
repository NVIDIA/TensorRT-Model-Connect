/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/llama/runtime/chat_templates.h"
#include "families/llama/runtime/kv_cache.h"
#include "families/llama/runtime/pipeline.h"
#include "families/llama/runtime/plugin_helpers.h"
#include "families/llama/runtime/speculative/pipeline.h"
#include "families/llama/runtime/tensor_names.h"
#include "trtmc/runtime/family_factory.h"
#ifdef TRTMC_HAS_EDGE_LLM
#include "families/llama/runtime/edge_llm/adapter.h"
#endif

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <limits>
#include <memory>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

namespace trtmc::llama {

namespace {

struct RuntimeConfig {
    std::int32_t hidden_size;
    std::int32_t num_layers;
    std::int32_t num_heads;
    std::int32_t num_key_value_heads;
    std::int32_t head_dim;
    std::int32_t vocab_size;
    std::int32_t bos_token_id;
    std::int32_t eos_token_id;
    std::int32_t pad_token_id;
    std::int32_t max_cache_length;
    std::string precision;
    std::string decoder_engine_layout;
    bool dynamic_kv_cache;
    bool fp8_kv_cache;
    bool native_kv_cache;
    // Empty unless the bundle names more than one stop token.
    std::vector<std::int32_t> eos_token_ids;
};

template <typename T>
T require_value(const nlohmann::json& json, const char* name) {
    if (!json.contains(name))
        throw std::runtime_error(std::string("llama runtime.json missing '") + name + "'");
    try {
        return json.at(name).get<T>();
    } catch (const nlohmann::json::exception&) {
        throw std::runtime_error(std::string("llama runtime.json has invalid '") + name + "'");
    }
}

std::int32_t require_int32(const nlohmann::json& json, const char* key) {
    return checked_bundle_int32(json.at(key), key);
}

RuntimeConfig parse_runtime_config(const BundleReader& bundle) {
    const std::string text = require_text_section(bundle, "runtime.json");
    nlohmann::json json;
    try {
        json = nlohmann::json::parse(text);
    } catch (const nlohmann::json::exception& error) {
        throw std::runtime_error("llama invalid runtime.json: " + std::string(error.what()));
    }
    if (!json.is_object())
        throw std::runtime_error("llama runtime.json must be an object");
    const bool dynamic_kv_cache = json.contains("dynamic_kv_cache");
    const bool packed_cache = json.contains("fp8_kv_cache");
    const bool multi_eos = json.contains("eos_token_ids");
    const std::size_t expected_fields = 12 + (json.contains("native_kv_cache") ? 2 : 0) +
                                        (dynamic_kv_cache ? 1 : 0) + (multi_eos ? 1 : 0) +
                                        (packed_cache ? 1 : 0);
    if (json.size() != expected_fields)
        throw std::runtime_error("llama runtime.json has an unexpected field set");
    if (json.contains("native_kv_cache") &&
        (!require_value<bool>(json, "native_kv_cache") ||
         require_int32(json, "native_kv_contract_version") != 1)) {
        throw std::runtime_error("llama runtime.json has an invalid native KV contract");
    }
    if (dynamic_kv_cache && !require_value<bool>(json, "dynamic_kv_cache"))
        throw std::runtime_error("llama runtime.json has an invalid dynamic KV contract");
    if (dynamic_kv_cache && json.contains("native_kv_cache"))
        throw std::runtime_error("llama runtime.json declares incompatible KV contracts");

    if (packed_cache &&
        (!require_value<bool>(json, "fp8_kv_cache") || dynamic_kv_cache ||
         json.contains("native_kv_cache") ||
         require_value<std::string>(json, "decoder_engine_layout") != "dual_profile"))
        throw std::runtime_error("llama runtime.json has an invalid packed FP8 cache contract");

    RuntimeConfig config{
        require_int32(json, "hidden_size"),
        require_int32(json, "num_hidden_layers"),
        require_int32(json, "num_attention_heads"),
        require_int32(json, "num_key_value_heads"),
        require_int32(json, "head_dim"),
        require_int32(json, "vocab_size"),
        require_int32(json, "bos_token_id"),
        require_int32(json, "eos_token_id"),
        require_int32(json, "pad_token_id"),
        require_int32(json, "max_cache_length"),
        require_value<std::string>(json, "precision"),
        require_value<std::string>(json, "decoder_engine_layout"),
        dynamic_kv_cache,
        packed_cache,
        json.contains("native_kv_cache"),
        {},
    };
    if (config.hidden_size <= 0 || config.num_layers <= 0 || config.num_heads <= 0 ||
        config.num_key_value_heads <= 0 || config.head_dim <= 0 || config.vocab_size <= 0 ||
        config.max_cache_length <= 0 || config.max_cache_length > INT32_MAX / 2 ||
        std::int64_t{config.num_key_value_heads} * config.head_dim > config.hidden_size ||
        config.bos_token_id >= config.vocab_size || config.eos_token_id >= config.vocab_size ||
        config.pad_token_id >= config.vocab_size) {
        throw std::runtime_error("llama runtime.json contains invalid dimensions");
    }
    if (multi_eos) {
        const auto& ids = json.at("eos_token_ids");
        if (!ids.is_array())
            throw std::runtime_error("llama runtime.json requires an EOS ID array");
        for (const auto& token : ids)
            config.eos_token_ids.push_back(checked_bundle_int32(token, "eos_token_ids"));
        if (config.eos_token_ids.empty())
            throw std::runtime_error("llama runtime.json has an empty 'eos_token_ids'");
        for (const std::int32_t token_id : config.eos_token_ids) {
            if (token_id < 0 || token_id >= config.vocab_size)
                throw std::runtime_error("llama runtime.json has an out-of-range 'eos_token_ids'");
        }
    }
    if (config.precision != "fp16" && config.precision != "bf16" && config.precision != "fp32") {
        throw std::runtime_error("llama runtime.json contains invalid precision");
    }
    if (config.decoder_engine_layout != "split" && config.decoder_engine_layout != "dual_profile") {
        throw std::runtime_error("llama runtime.json contains invalid decoder_engine_layout");
    }
    if (config.dynamic_kv_cache && config.decoder_engine_layout != "dual_profile") {
        throw std::runtime_error("runtime-sized Llama KV cache requires a dual-profile engine");
    }
    return config;
}

DType cache_dtype(const RuntimeConfig& config) {
    if (config.fp8_kv_cache)
        return DType::kFloat8E4M3;
    const auto& precision = config.precision;
    if (precision == "fp16")
        return DType::kFloat16;
    if (precision == "bf16")
        return DType::kBFloat16;
    return DType::kFloat32;
}

LlamaKvCacheNames make_kv_names(std::int32_t num_layers) {
    LlamaKvCacheNames names;
    for (std::int32_t layer = 0; layer < num_layers; ++layer) {
        names.cache_k.push_back(llama_layer_tensor_name("cache_k", layer));
        names.cache_v.push_back(llama_layer_tensor_name("cache_v", layer));
        names.present_k.push_back(llama_layer_tensor_name("present_k", layer));
        names.present_v.push_back(llama_layer_tensor_name("present_v", layer));
    }
    return names;
}

std::string chat_template(const BundleReader& bundle) {
    const auto* section = bundle.find_section("chat_template.jinja");
    if (section == nullptr || section->length == 0)
        return {};
    const auto data = bundle.read_section("chat_template.jinja");
    return {data.begin(), data.end()};
}

struct DecoderModules {
    std::unique_ptr<ITrtModule> prefill;
    std::unique_ptr<ITrtModule> decode;
};

std::int32_t prefill_token_limit(const ITrtModule& module) {
    const auto shape =
        module.input_profile_shape("token_id", module.profile_idx(), ProfileShapeSelector::kMax);
    if (!module.has_input("token_id") || module.tensor_dtype("token_id") != DType::kInt32 ||
        shape.size() != 1 || shape.front() <= 0 || shape.front() > INT32_MAX)
        throw std::runtime_error("llama prefill engine has no valid token profile");
    return static_cast<std::int32_t>(shape.front());
}

std::uint64_t checked_multiply(std::uint64_t left, std::uint64_t right) {
    if (left != 0 && right > std::numeric_limits<std::uint64_t>::max() / left)
        throw std::overflow_error("llama KV cache byte accounting overflow");
    return left * right;
}

std::int32_t runtime_cache_rows(const FamilyContext& context, const RuntimeConfig& config,
                                const DecoderModules& modules) {
    const std::string first_cache = llama_layer_tensor_name("cache_k", 0);
    const bool decode_dynamic = modules.decode->input_is_dynamic(first_cache);
    const bool prefill_dynamic = modules.prefill->input_is_dynamic(first_cache);
    if (decode_dynamic != config.dynamic_kv_cache || prefill_dynamic != config.dynamic_kv_cache) {
        throw std::runtime_error("llama runtime.json does not match the engine KV row contract");
    }
    if (context.kv_cache_size_bytes == 0)
        return config.max_cache_length;

    const std::uint64_t kv_dim =
        checked_multiply(static_cast<std::uint64_t>(config.num_key_value_heads),
                         static_cast<std::uint64_t>(config.head_dim));
    const std::uint64_t row_bytes = checked_multiply(
        checked_multiply(checked_multiply(static_cast<std::uint64_t>(config.num_layers), kv_dim),
                         static_cast<std::uint64_t>(dtype_size(cache_dtype(config)))),
        2);
    const std::uint64_t requested_rows = context.kv_cache_size_bytes / row_bytes;
    if (requested_rows == 0) {
        throw std::invalid_argument("--kv-cache-size is smaller than one Llama KV cache row");
    }
    return static_cast<std::int32_t>(
        std::min(requested_rows, static_cast<std::uint64_t>(config.max_cache_length)));
}

DecoderModules load_modules(const FamilyContext& context, const RuntimeConfig& config) {
    DecoderModules modules;
    if (config.decoder_engine_layout == "split") {
        modules.decode = load_engine(
            context.backend, require_section(context.reader, "engine.plan"), "llama decoder");
        modules.prefill = load_engine(
            context.backend, require_section(context.reader, "prefill.plan"), "llama prefill");
        return modules;
    }

    const auto& plan = require_section(context.reader, "engine.plan");
    auto dual = context.backend.create_dual_profile_modules(plan.data(), plan.size(), {});
    if (dual.decode == nullptr || !dual.decode->ok() || dual.prefill == nullptr ||
        !dual.prefill->ok()) {
        throw std::runtime_error("llama dual-profile engine did not create both contexts");
    }
    modules.prefill = std::move(dual.prefill);
    modules.decode = std::move(dual.decode);
    return modules;
}

} // namespace

ITask* create(const FamilyContext& context) {
    if (context.reader.find_section("speculative.json") != nullptr)
        return new speculative::Pipeline(context);

    if (context.reader.find_section("edge_llm.json")) {
        if (context.kv_cache_size_bytes != 0)
            throw std::invalid_argument("Llama Edge does not support --kv-cache-size overrides");
#ifdef TRTMC_HAS_EDGE_LLM
        return edge_llm::create(context.reader);
#else
        throw std::runtime_error("Llama Edge bundle requires -DTRTMC_ENABLE_EDGELLM=ON; rebuild "
                                 "and install Model Connect");
#endif
    }
    const RuntimeConfig config = parse_runtime_config(context.reader);
    if (context.kv_cache_size_bytes != 0 && !config.dynamic_kv_cache) {
        throw std::invalid_argument(
            "--kv-cache-size requires a bundle built with --dynamic-kv-cache");
    }
    DecoderModules modules = load_modules(context, config);
    const auto query_limit = prefill_token_limit(*modules.prefill);
    const LlamaKvPlanLayout kv_layout{
        config.num_layers,   config.max_cache_length, config.num_key_value_heads, config.head_dim,
        cache_dtype(config), config.native_kv_cache,  config.dynamic_kv_cache};
    validate_llama_kv_plan(*modules.decode, kv_layout, 1);
    validate_llama_kv_plan(*modules.prefill, kv_layout, query_limit);
    const std::int32_t cache_rows = runtime_cache_rows(context, config, modules);
    const cudaStream_t stream = modules.decode->stream();
    const std::int32_t kv_dim = config.num_key_value_heads * config.head_dim;
    auto state =
        std::make_unique<LlamaKvCache>(config.num_layers, cache_rows, kv_dim, stream,
                                       cache_dtype(config), make_kv_names(config.num_layers));
    if (!state->ok())
        throw std::runtime_error("llama failed to create KV cache");
    std::cerr << "[trtmc] KV cache rows=" << cache_rows
              << " (bundle max=" << config.max_cache_length << ")\n";

    LlamaTextGenConfig text_config;
    text_config.primary_task = context.reader.info().task;
    text_config.vocab_size = config.vocab_size;
    text_config.id_bos = config.bos_token_id;
    text_config.id_eos = config.eos_token_id;
    text_config.id_eos_ids = config.eos_token_ids;
    text_config.chat_template_format =
        llama_detect_chat_template_format(chat_template(context.reader));
    text_config.prefill_max_length = query_limit;
    text_config.num_layers = config.num_layers;

    return new LlamaTextGenerationPipeline(std::move(modules.decode), std::move(state),
                                           std::move(text_config), create_tokenizer(context.reader),
                                           std::move(modules.prefill), nullptr);
}

} // namespace trtmc::llama

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    const auto& task = context.reader.info().task;
    if (task != trtmc::ITextGeneration::kTask && task != trtmc::internal::ITextContinuation::kTask)
        throw std::invalid_argument("Llama requires a text continuation bundle");
    return trtmc::llama::create(context);
}
