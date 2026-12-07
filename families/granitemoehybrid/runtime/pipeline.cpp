/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/granitemoehybrid/runtime/pipeline.h"

#include "families/granitemoehybrid/runtime/sampler.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <variant>

namespace trtmc::granitemoehybrid {

namespace {

using internal::ConfigField;
using internal::ConfigKind;

constexpr std::int32_t kDefaultMaxNewTokens = 128;

std::int32_t requested_new_tokens(const TextGenerationConfig& cfg) {
    return cfg.max_new_tokens > 0 ? cfg.max_new_tokens : kDefaultMaxNewTokens;
}

// The prompt and the requested new tokens must fit the KV cache.
void require_fits(std::size_t prompt_tokens, std::int32_t max_new, std::int32_t capacity) {
    if (max_new > capacity || prompt_tokens > static_cast<std::size_t>(capacity - max_new))
        throw std::invalid_argument("Granite 4.0 Hybrid prompt plus max_new_tokens exceed the "
                                    "bundle's max_sequence_length (" +
                                    std::to_string(capacity) + ")");
}

const ConfigField kTextFields[] = {
    {"max_new_tokens", ConfigKind::I64, std::int64_t{kDefaultMaxNewTokens}, "Generation token cap"},
    {"temperature", ConfigKind::F64, 1.0, "Sampling temperature; zero selects greedy"},
    {"top_k", ConfigKind::I64, std::int64_t{1}, "Top-k sampling"},
    {"top_p", ConfigKind::F64, 1.0, "Nucleus probability"},
    {"min_p", ConfigKind::F64, 0.0, "Minimum relative probability"},
    {"seed", ConfigKind::I64, std::int64_t{-1}, "Sampling seed"},
};

TextGenerationConfig text_config(internal::ConfigView supplied) {
    internal::validate_config(kTextFields, supplied);
    const auto integer = [&](std::string_view name) {
        const auto value = *internal::config_get<std::int64_t>(supplied, kTextFields, name);
        if (value < std::numeric_limits<std::int32_t>::min() ||
            value > std::numeric_limits<std::int32_t>::max())
            throw internal::ConfigError("Granite 4.0 Hybrid config integer is out of range");
        return static_cast<std::int32_t>(value);
    };
    const auto number = [&](std::string_view name) {
        const auto value = *internal::config_get<double>(supplied, kTextFields, name);
        if (!std::isfinite(value) || value < 0 || value > std::numeric_limits<float>::max())
            throw internal::ConfigError("Granite 4.0 Hybrid sampling value is out of range");
        return static_cast<float>(value);
    };
    TextGenerationConfig cfg;
    cfg.max_new_tokens = integer("max_new_tokens");
    cfg.top_k = integer("top_k");
    cfg.seed = integer("seed");
    cfg.temperature = number("temperature");
    cfg.top_p = number("top_p");
    cfg.min_p = number("min_p");
    if (cfg.max_new_tokens <= 0 || cfg.top_k < 0 || cfg.top_p > 1 || cfg.min_p > 1)
        throw internal::ConfigError("Granite 4.0 Hybrid generation config is out of range");
    return cfg;
}

class Lease {
  public:
    explicit Lease(std::atomic<bool>& active) : active_(active) {
        if (active_.exchange(true))
            throw std::invalid_argument(
                "Granite 4.0 Hybrid model already has an active generation");
    }
    ~Lease() { active_.store(false); }
    Lease(const Lease&) = delete;
    Lease& operator=(const Lease&) = delete;

  private:
    std::atomic<bool>& active_;
};

double elapsed_ms(std::chrono::steady_clock::time_point since) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - since)
        .count();
}

void copy_logits(const TensorMap& outputs, std::int32_t vocab, std::vector<float>& logits) {
    const auto it = outputs.find("logits");
    if (it == outputs.end() || it->second.data == nullptr ||
        it->second.shape != std::vector<std::int64_t>{1, vocab} ||
        it->second.dtype != DType::kFloat32)
        throw std::runtime_error("Granite 4.0 Hybrid engine returned no [1, vocab] float32 logits");
    logits.resize(static_cast<std::size_t>(vocab));
    std::memcpy(logits.data(), it->second.data, logits.size() * sizeof(float));
    if (!std::all_of(logits.begin(), logits.end(),
                     [](float value) { return std::isfinite(value); }))
        throw std::runtime_error("Granite 4.0 Hybrid engine returned non-finite logits");
}

void check_cuda(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("Granite 4.0 Hybrid state transfer: ") +
                                 cudaGetErrorString(status));
}

void require_tensor(const ITrtModule& module, const std::string& name,
                    const std::vector<std::int64_t>& shape, DType dtype, bool input) {
    if (!(input ? module.has_input(name) : module.has_output(name)) ||
        module.tensor_dtype(name) != dtype || module.tensor_shape(name) != shape)
        throw std::runtime_error("Granite 4.0 Hybrid engine has invalid tensor " + name);
}

} // namespace

Pipeline::Pipeline(std::unique_ptr<ITrtModule> module, std::unique_ptr<Tokenizer> tokenizer,
                   PipelineConfig config)
    : module_(std::move(module)), tokenizer_(std::move(tokenizer)), config_(std::move(config)),
      mask_(static_cast<std::size_t>(config_.capacity) + 1, 0) {
    if (!module_ || !module_->ok() || !tokenizer_)
        throw std::runtime_error("Granite 4.0 Hybrid requires a valid engine and tokenizer");
    require_tensor(*module_, "token_id", {1}, DType::kInt32, true);
    require_tensor(*module_, "attention_mask", {config_.capacity + 1}, DType::kInt32, true);
    require_tensor(*module_, "logits", {1, config_.vocab}, DType::kFloat32, false);
    if (module_->input_info().size() != 2 + 2 * config_.layers.size() ||
        module_->output_info().size() != 1 + 2 * config_.layers.size())
        throw std::runtime_error("Granite 4.0 Hybrid engine has unexpected inputs or outputs");
    for (std::size_t i = 0; i < config_.layers.size(); ++i) {
        const std::string suffix = "_" + std::to_string(i);
        if (config_.layers[i].attention) {
            for (const std::string stem : {"k", "v"})
                add_state("cache_" + stem + suffix, "present_" + stem + suffix,
                          {config_.capacity, config_.kv_width}, {1, config_.kv_width},
                          config_.dtype, true);
        } else {
            const std::vector<std::int64_t> conv_shape{config_.conv_width, config_.conv_taps};
            add_state("conv_in" + suffix, "conv_out" + suffix, conv_shape, conv_shape,
                      config_.dtype, false);
            add_state("ssm_in" + suffix, "ssm_out" + suffix, config_.ssm_shape, config_.ssm_shape,
                      DType::kFloat32, false);
        }
    }
    module_->set_timing_label("granitemoehybrid token step");
    module_->enable_cuda_graph();
}

void Pipeline::add_state(const std::string& input, const std::string& output,
                         const std::vector<std::int64_t>& input_shape,
                         const std::vector<std::int64_t>& output_shape, DType dtype, bool append) {
    require_tensor(*module_, input, input_shape, dtype, true);
    require_tensor(*module_, output, output_shape, dtype, false);
    const auto stream = module_->stream();
    auto& state =
        state_.emplace_back(StateBinding{DeviceTensor(input_shape, dtype, stream),
                                         DeviceTensor(output_shape, dtype, stream), append});
    if (!state.previous.ok() || !state.present.ok())
        throw std::runtime_error("Granite 4.0 Hybrid could not allocate engine state");
    module_->bind_external(input, state.previous.data());
    module_->bind_external(output, state.present.data());
}

void Pipeline::reset() {
    module_->reset_execution_context();
    for (auto& state : state_)
        check_cuda(
            cudaMemsetAsync(state.previous.data(), 0, state.previous.nbytes(), module_->stream()));
    std::fill(mask_.begin(), mask_.end(), 0);
    mask_.back() = 1;
    position_ = 0;
}

void Pipeline::advance(std::int32_t id, std::vector<float>* logits) {
    if (position_ >= config_.capacity)
        throw std::runtime_error("Granite 4.0 Hybrid context is full");
    const TensorMap inputs{
        {"token_id", Tensor{&id, {1}, DType::kInt32}},
        {"attention_mask", Tensor{mask_.data(), {config_.capacity + 1}, DType::kInt32}},
    };
    if (logits) {
        copy_logits(module_->forward(inputs), config_.vocab, *logits);
    } else {
        module_->forward_async(inputs);
        module_->sync();
    }
    const auto stream = module_->stream();
    for (auto& state : state_) {
        const auto bytes = state.present.nbytes();
        const auto offset = state.append ? static_cast<std::size_t>(position_) * bytes : 0;
        auto* destination = static_cast<char*>(state.previous.data()) + offset;
        check_cuda(cudaMemcpyAsync(destination, state.present.data(), bytes,
                                   cudaMemcpyDeviceToDevice, stream));
    }
    mask_[static_cast<std::size_t>(position_++)] = 1;
}

std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::ITextContinuation>(*this, kTextFields)};
}

TextResult Pipeline::run(const internal::TextContinuationRequest& request,
                         internal::ConfigView config) {
    const auto cfg = text_config(config);
    Lease lease(active_);
    if (cfg.max_new_tokens >= config_.capacity)
        throw std::invalid_argument(
            "Granite 4.0 Hybrid requires room for at least one prompt token");
    std::vector<std::int32_t> input;
    if (const auto* text = std::get_if<std::string_view>(&request.prefix)) {
        input = tokenizer_->encode(*text, config_.capacity - cfg.max_new_tokens);
    } else {
        const auto ids = std::get<Span<const std::int32_t>>(request.prefix);
        require_fits(ids.size(), requested_new_tokens(cfg), config_.capacity);
        input.assign(ids.begin(), ids.end());
    }
    if (input.empty())
        throw std::invalid_argument("Granite 4.0 Hybrid requires a nonempty prompt");
    if (std::any_of(input.begin(), input.end(),
                    [&](auto id) { return id < 0 || id >= config_.vocab; }))
        throw std::invalid_argument("Granite 4.0 Hybrid input token is outside the vocabulary");

    SamplingParams params;
    params.temperature = cfg.temperature;
    params.top_k = cfg.top_k;
    params.top_p = cfg.top_p;
    params.min_p = cfg.min_p;
    params.seed = cfg.seed;
    params.eos_token_ids = config_.stop_ids;
    auto sampler = create_sampler(params);
    reset();
    const auto prefill_start = std::chrono::steady_clock::now();
    std::vector<float> logits;
    for (std::size_t i = 0; i < input.size(); ++i)
        advance(input[i], i + 1 == input.size() ? &logits : nullptr);
    const double prefill_ms = elapsed_ms(prefill_start);
    const auto decode_start = std::chrono::steady_clock::now();
    std::vector<std::int32_t> output;
    for (std::int32_t i = 0; i < cfg.max_new_tokens; ++i) {
        const auto next = sampler->sample(logits.data(), config_.vocab, params);
        output.push_back(next.token_id);
        if (next.is_eos || i + 1 == cfg.max_new_tokens)
            break;
        advance(next.token_id, &logits);
    }
    module_->sync();
    return TextResult(tokenizer_->decode(output), output, prefill_ms, elapsed_ms(decode_start));
}

} // namespace trtmc::granitemoehybrid
