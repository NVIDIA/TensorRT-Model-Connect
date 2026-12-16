/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/deepseek_v2/runtime/chat_templates.h"
#include "families/deepseek_v2/runtime/distributed_runtime.h"
#include "families/deepseek_v2/runtime/kv_cache.h"
#include "families/deepseek_v2/runtime/pipeline.h"
#include "families/deepseek_v2/runtime/plugin_helpers.h"
#include "families/deepseek_v2/runtime/tensor_names.h"
#include "trtmc/internal/model.h"
#include "trtmc/internal/text.h"
#include "trtmc/runtime/family_factory.h"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace trtmc::deepseek_v2 {

namespace {

using internal::ITextContinuation;

const internal::ConfigField kContinuationFields[] = {
    {"max_new_tokens", internal::ConfigKind::I64, std::nullopt,
     "Maximum greedy continuation length"},
};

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
    std::int32_t tensor_parallel_size;
    std::string tensor_parallel_mode;
    std::string precision;
    std::string decoder_engine_layout;
    std::vector<std::int32_t> additional_eos;
};

template <typename T>
T require_value(const nlohmann::json& json, const char* name) {
    if (!json.contains(name))
        throw std::runtime_error(std::string("deepseek_v2 runtime.json missing '") + name + "'");
    try {
        return json.at(name).get<T>();
    } catch (const nlohmann::json::exception&) {
        throw std::runtime_error(std::string("deepseek_v2 runtime.json has invalid '") + name +
                                 "'");
    }
}

std::int32_t require_eos_token(const nlohmann::json& json) {
    if (!json.contains("eos_token_id"))
        throw std::runtime_error("deepseek_v2 runtime.json missing 'eos_token_id'");
    const auto& value = json.at("eos_token_id");
    if (value.is_number_integer())
        return value.get<std::int32_t>();
    if (value.is_array() && !value.empty() && value.front().is_number_integer())
        return value.front().get<std::int32_t>();
    throw std::runtime_error("deepseek_v2 runtime.json has invalid 'eos_token_id'");
}

std::vector<std::int32_t> additional_eos_tokens(const nlohmann::json& eos,
                                                std::int32_t vocabulary) {
    std::vector<std::int32_t> ids;
    if (!eos.is_array())
        return ids;
    for (std::size_t index = 1; index < eos.size(); ++index) {
        if (!eos[index].is_number_integer())
            throw std::runtime_error("GLM continuation requires integer EOS IDs");
        const auto id = eos[index].get<std::int64_t>();
        if (id < 0 || id >= vocabulary)
            throw std::runtime_error("GLM EOS ID is outside the vocabulary");
        ids.push_back(static_cast<std::int32_t>(id));
    }
    return ids;
}

RuntimeConfig parse_runtime_config(const BundleReader& bundle, bool continuation) {
    const std::string text = require_text_section(bundle, "runtime.json");
    nlohmann::json json;
    try {
        json = nlohmann::json::parse(text);
    } catch (const nlohmann::json::exception& error) {
        throw std::runtime_error("deepseek_v2 invalid runtime.json: " + std::string(error.what()));
    }
    if (!json.is_object())
        throw std::runtime_error("deepseek_v2 runtime.json must be an object");
    if (json.size() != 14)
        throw std::runtime_error("deepseek_v2 runtime.json has an unexpected field set");

    RuntimeConfig config{
        require_value<std::int32_t>(json, "hidden_size"),
        require_value<std::int32_t>(json, "num_hidden_layers"),
        require_value<std::int32_t>(json, "num_attention_heads"),
        require_value<std::int32_t>(json, "num_key_value_heads"),
        require_value<std::int32_t>(json, "head_dim"),
        require_value<std::int32_t>(json, "vocab_size"),
        require_value<std::int32_t>(json, "bos_token_id"),
        require_eos_token(json),
        require_value<std::int32_t>(json, "pad_token_id"),
        require_value<std::int32_t>(json, "max_cache_length"),
        require_value<std::int32_t>(json, "tensor_parallel_size"),
        require_value<std::string>(json, "tensor_parallel_mode"),
        require_value<std::string>(json, "precision"),
        require_value<std::string>(json, "decoder_engine_layout"),
        {},
    };
    if (config.hidden_size <= 0 || config.num_layers <= 0 || config.num_heads <= 0 ||
        config.num_key_value_heads <= 0 || config.head_dim <= 0 || config.vocab_size <= 0 ||
        config.max_cache_length <= 0 || config.tensor_parallel_size <= 0) {
        throw std::runtime_error("deepseek_v2 runtime.json contains invalid dimensions");
    }
    (void)rank_local_kv_dim(config.num_key_value_heads, config.head_dim,
                            config.tensor_parallel_size);
    if (config.precision != "fp16" && config.precision != "bf16" && config.precision != "fp32") {
        throw std::runtime_error("deepseek_v2 runtime.json contains invalid precision");
    }
    if (config.decoder_engine_layout != "single" && config.decoder_engine_layout != "split" &&
        config.decoder_engine_layout != "dual_profile") {
        throw std::runtime_error("deepseek_v2 runtime.json contains invalid decoder_engine_layout");
    }
    if (config.decoder_engine_layout != "dual_profile" && config.tensor_parallel_size != 1)
        throw std::runtime_error(
            "deepseek_v2 non-dual-profile engines require tensor_parallel_size=1");
    const std::string expected_mode =
        config.tensor_parallel_size > 1 ? "tensor_parallel" : "single";
    if (config.tensor_parallel_mode != expected_mode)
        throw std::runtime_error("deepseek_v2 runtime.json has inconsistent tensor_parallel_mode");
    if (continuation) {
        if (config.decoder_engine_layout != "single" || config.precision != "bf16")
            throw std::runtime_error("GLM continuation requires a single BF16 decoder");
        if (config.eos_token_id < 0 || config.eos_token_id >= config.vocab_size)
            throw std::runtime_error("GLM EOS ID is outside the vocabulary");
        config.additional_eos = additional_eos_tokens(json.at("eos_token_id"), config.vocab_size);
    }
    return config;
}

DType cache_dtype(const std::string& precision) {
    if (precision == "fp16")
        return DType::kFloat16;
    if (precision == "bf16")
        return DType::kBFloat16;
    return DType::kFloat32;
}

DeepseekV2KvCacheNames make_kv_names(std::int32_t num_layers) {
    DeepseekV2KvCacheNames names;
    for (std::int32_t layer = 0; layer < num_layers; ++layer) {
        names.cache_k.push_back(deepseek_v2_layer_tensor_name("cache_k", layer));
        names.cache_v.push_back(deepseek_v2_layer_tensor_name("cache_v", layer));
        names.present_k.push_back(deepseek_v2_layer_tensor_name("present_k", layer));
        names.present_v.push_back(deepseek_v2_layer_tensor_name("present_v", layer));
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
    std::shared_ptr<void> distributed_owner;
};

DecoderModules load_modules(const FamilyContext& context, const RuntimeConfig& config,
                            bool stream_weights) {
    DistributedRuntimeGroup group = initialize_tensor_parallel_group(config.tensor_parallel_size);
    DecoderModules modules;
    modules.distributed_owner = group.owner;
    if (config.decoder_engine_layout == "single") {
        modules.decode =
            load_engine(context.backend, require_section(context.reader, "engine.plan"),
                        "deepseek_v2 decoder", stream_weights);
        return modules;
    }
    if (config.decoder_engine_layout == "split") {
        modules.decode = load_engine(
            context.backend, require_section(context.reader, "engine.plan"), "deepseek_v2 decoder");
        modules.prefill =
            load_engine(context.backend, require_section(context.reader, "prefill.plan"),
                        "deepseek_v2 prefill");
        return modules;
    }

    ModuleCreateOptions options;
    if (config.tensor_parallel_size > 1) {
        options.distributed_communicator = group.communicator;
        options.distributed_owner = group.owner;
    }
    const std::string section = config.tensor_parallel_size > 1
                                    ? "engine.rank" + std::to_string(group.rank) + ".plan"
                                    : std::string("engine.plan");
    const auto& plan = require_section(context.reader, section);
    auto dual = context.backend.create_dual_profile_modules(plan.data(), plan.size(), options);
    if (dual.decode == nullptr || !dual.decode->ok() || dual.prefill == nullptr ||
        !dual.prefill->ok()) {
        throw std::runtime_error("deepseek_v2 dual-profile engine did not create both contexts");
    }
    modules.prefill = std::move(dual.prefill);
    modules.decode = std::move(dual.decode);
    return modules;
}

class Continuation final : public internal::IModel, public ITextContinuation {
  public:
    Continuation(std::unique_ptr<DeepseekV2TextGenerationPipeline> pipeline,
                 std::shared_ptr<ITokenizer> tokenizer, std::int32_t capacity,
                 std::int32_t vocabulary)
        : pipeline_(std::move(pipeline)), tokenizer_(std::move(tokenizer)), capacity_(capacity),
          vocabulary_(vocabulary) {}

    const char* task() const noexcept override { return ITextContinuation::kTask.data(); }
    std::vector<internal::TaskInstance> task_bindings() override {
        return {internal::bind<ITextContinuation>(*this, kContinuationFields)};
    }

    TextResult run(const internal::TextContinuationRequest& request,
                   internal::ConfigView config) override {
        internal::validate_config(kContinuationFields, config);
        const auto maximum =
            internal::config_get<std::int64_t>(config, kContinuationFields, "max_new_tokens");
        const std::lock_guard lock(mutex_);
        auto ids = prefix_ids(request.prefix);
        if (ids.empty() || ids.size() > static_cast<std::size_t>(capacity_))
            throw std::invalid_argument("GLM requires a non-empty prefix within the context limit");
        const auto remaining = capacity_ - static_cast<std::int32_t>(ids.size());
        if (maximum && (*maximum < 0 || *maximum > remaining))
            throw internal::ConfigError("GLM max_new_tokens must fit the remaining context");
        TextGenerationConfig generation;
        generation.max_new_tokens =
            static_cast<std::int32_t>(maximum.value_or(std::min(32, remaining)));
        return pipeline_->generate_text_ids(ids, generation);
    }

  private:
    std::vector<std::int32_t> prefix_ids(const internal::TextSource& prefix) const {
        if (const auto* text = std::get_if<std::string_view>(&prefix))
            return tokenizer_->encode(std::string(*text));
        const auto ids = std::get<Span<const std::int32_t>>(prefix);
        if (ids.empty() || !ids.data() || ids.size() > static_cast<std::size_t>(capacity_))
            throw std::invalid_argument("GLM token prefix must fit the context limit");
        for (const auto id : ids) {
            if (id < 0 || id >= vocabulary_)
                throw std::invalid_argument("GLM token prefix contains an invalid ID");
        }
        return {ids.begin(), ids.end()};
    }

    std::unique_ptr<DeepseekV2TextGenerationPipeline> pipeline_;
    std::shared_ptr<ITokenizer> tokenizer_;
    std::int32_t capacity_;
    std::int32_t vocabulary_;
    std::mutex mutex_;
};

} // namespace

ITask* create(const FamilyContext& context) {
    const bool stream_weights = context.reader.info().task == ITextContinuation::kTask;
    const RuntimeConfig config = parse_runtime_config(context.reader, stream_weights);
    DecoderModules modules = load_modules(context, config, stream_weights);
    const cudaStream_t stream = modules.decode->stream();
    const std::int32_t kv_dim =
        rank_local_kv_dim(config.num_key_value_heads, config.head_dim, config.tensor_parallel_size);
    auto state = std::make_unique<DeepseekV2KvCache>(config.num_layers, config.max_cache_length,
                                                     kv_dim, stream, cache_dtype(config.precision),
                                                     make_kv_names(config.num_layers));
    if (!state->ok())
        throw std::runtime_error("deepseek_v2 failed to create KV cache");

    DeepseekV2TextGenConfig text_config;
    text_config.vocab_size = config.vocab_size;
    text_config.id_bos = config.bos_token_id;
    text_config.id_eos = config.eos_token_id;
    text_config.additional_eos = config.additional_eos;
    text_config.enable_cuda_graph = !stream_weights;
    text_config.chat_template_format =
        deepseek_v2_detect_chat_template_format(chat_template(context.reader));
    text_config.prefill_max_length = config.max_cache_length;
    text_config.num_layers = config.num_layers;

    auto tokenizer = create_tokenizer(context.reader);
    auto pipeline = std::make_unique<DeepseekV2TextGenerationPipeline>(
        std::move(modules.decode), std::move(state), std::move(text_config), tokenizer,
        std::move(modules.prefill), std::move(modules.distributed_owner));
    if (stream_weights)
        return new Continuation(std::move(pipeline), std::move(tokenizer), config.max_cache_length,
                                config.vocab_size);
    return pipeline.release();
}

} // namespace trtmc::deepseek_v2

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("deepseek_v2 does not support --kv-cache-size");
    return trtmc::deepseek_v2::create(context);
}
