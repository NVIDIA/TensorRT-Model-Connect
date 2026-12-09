/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/deepseek_v4/runtime/pipeline.h"

#include "families/deepseek_v4/runtime/tensor_names.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cuda_runtime_api.h>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <variant>

namespace trtmc::deepseek_v4 {

namespace {

using internal::ConfigField;
using internal::ConfigKind;

constexpr std::int32_t kDefaultMaxNewTokens = 128;

const ConfigField kTextFields[] = {
    {"max_new_tokens", ConfigKind::I64, std::nullopt,
     "Generation token cap (omitted uses remaining sequence capacity up to 128)"},
    {"temperature", ConfigKind::F64, 1.0, "Sampling temperature; zero selects greedy"},
    {"top_k", ConfigKind::I64, std::int64_t{1}, "Top-k sampling"},
    {"top_p", ConfigKind::F64, 1.0, "Nucleus probability"},
    {"min_p", ConfigKind::F64, 0.0, "Minimum relative probability"},
    {"seed", ConfigKind::I64, std::int64_t{-1}, "Sampling seed"},
    {"eos_token_id", ConfigKind::I64, std::int64_t{-1}, "Stop token override"},
};

TextGenerationConfig parse_text_config(internal::ConfigView supplied, bool& explicit_max_new) {
    internal::validate_config(kTextFields, supplied);
    const auto get_int = [&](std::string_view name) {
        const auto value = *internal::config_get<std::int64_t>(supplied, kTextFields, name);
        if (value < std::numeric_limits<std::int32_t>::min() ||
            value > std::numeric_limits<std::int32_t>::max())
            throw internal::ConfigError("DeepSeek-V4 config integer is out of range");
        return static_cast<std::int32_t>(value);
    };
    const auto get_double = [&](std::string_view name) {
        const auto value = *internal::config_get<double>(supplied, kTextFields, name);
        if (!std::isfinite(value) || value < 0.0 || value > std::numeric_limits<float>::max())
            throw internal::ConfigError("DeepSeek-V4 sampling value is out of range");
        return value;
    };
    TextGenerationConfig cfg;
    const auto opt_max_new =
        internal::config_get<std::int64_t>(supplied, kTextFields, "max_new_tokens");
    explicit_max_new = opt_max_new.has_value();
    if (explicit_max_new) {
        if (*opt_max_new <= 0 || *opt_max_new > std::numeric_limits<std::int32_t>::max())
            throw internal::ConfigError("DeepSeek-V4 max_new_tokens is out of range");
        cfg.max_new_tokens = static_cast<std::int32_t>(*opt_max_new);
    } else {
        cfg.max_new_tokens = 0;
    }
    cfg.top_k = get_int("top_k");
    cfg.seed = get_int("seed");
    cfg.eos_token_id = get_int("eos_token_id");
    const double temp_d = get_double("temperature");
    const double top_p_d = get_double("top_p");
    const double min_p_d = get_double("min_p");
    if (cfg.top_k < 0 || top_p_d > 1.0 || min_p_d > 1.0)
        throw internal::ConfigError("DeepSeek-V4 generation config is out of range");
    if (temp_d > 0.0 && static_cast<float>(temp_d) == 0.0F)
        throw internal::ConfigError("DeepSeek-V4 positive temperature underflows float32");
    cfg.temperature = static_cast<float>(temp_d);
    cfg.top_p = static_cast<float>(top_p_d);
    cfg.min_p = static_cast<float>(min_p_d);
    return cfg;
}

void reject_unsupported(const TextGenerationConfig& cfg) {
    if (cfg.repetition_penalty != 1.0F)
        throw std::invalid_argument("DeepSeek-V4 does not support repetition_penalty");
    if (!cfg.lora_adapter_id.empty())
        throw std::invalid_argument("DeepSeek-V4 does not support LoRA adapters");
    if (cfg.stop_on_boxed_answer)
        throw std::invalid_argument("DeepSeek-V4 does not support stop_on_boxed_answer");
    const std::string& mode = cfg.text_generation_mode;
    if (!mode.empty() && mode != "auto" && mode != "autoregressive" && mode != "ar")
        throw std::invalid_argument("DeepSeek-V4 supports only autoregressive generation");
}

void require_fits(std::size_t prompt_tokens, std::int32_t max_new, std::int32_t capacity) {
    if (max_new > capacity || prompt_tokens > static_cast<std::size_t>(capacity - max_new)) {
        throw std::invalid_argument(
            "DeepSeek-V4 prompt plus max_new_tokens exceed max_sequence_length (" +
            std::to_string(capacity) + ")");
    }
}

class Lease {
  public:
    explicit Lease(std::atomic<bool>& active) : active_(active) {
        if (active_.exchange(true))
            throw std::invalid_argument("DeepSeek-V4 model already has an active generation");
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

} // namespace

Pipeline::Pipeline(std::vector<std::unique_ptr<ITrtModule>> stages,
                   std::unique_ptr<CacheState> state, std::unique_ptr<Tokenizer> tokenizer,
                   std::vector<std::uint16_t> embeddings, std::vector<std::int32_t> tid2eid,
                   PipelineConfig config)
    : stages_(std::move(stages)), state_(std::move(state)), tokenizer_(std::move(tokenizer)),
      embeddings_(std::move(embeddings)), tid2eid_(std::move(tid2eid)), config_(std::move(config)) {
    if (stages_.empty() || !state_ || !state_->ok() || !tokenizer_)
        throw std::runtime_error("DeepSeek-V4 pipeline needs valid stages, state and tokenizer");
    hidden_host_.resize(static_cast<std::size_t>(config_.hc_mult) *
                        static_cast<std::size_t>(config_.hidden_size));
    hash_host_.resize(
        config_.hash_layers.size(),
        std::vector<std::int32_t>(static_cast<std::size_t>(config_.num_experts_per_tok)));
    for (std::size_t i = 0; i < stages_.size(); ++i) {
        state_->bind_stage(*stages_[i], config_.stages[i]);
        if (i > 0) {
            void* prev_hidden = stages_[i - 1]->device_ptr("next_hidden");
            if (prev_hidden == nullptr)
                throw std::runtime_error("DeepSeek-V4 stage missing next_hidden device buffer");
            stages_[i]->bind_external("hidden", prev_hidden);
        }
    }
}

std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::ITextContinuation>(*this, kTextFields)};
}

SamplingParams Pipeline::sampling_params(const TextGenerationConfig& cfg) const {
    SamplingParams params;
    params.temperature = cfg.temperature;
    params.top_k = cfg.top_k;
    params.top_p = cfg.top_p;
    params.min_p = cfg.min_p;
    params.seed = cfg.seed;
    params.eos_token_ids =
        cfg.eos_token_id >= 0 ? std::vector<std::int32_t>{cfg.eos_token_id} : config_.eos_token_ids;
    return params;
}

TextResult Pipeline::run(const internal::TextContinuationRequest& request,
                         internal::ConfigView config) {
    bool explicit_max_new = false;
    auto cfg = parse_text_config(config, explicit_max_new);
    if (cfg.eos_token_id < -1 || cfg.eos_token_id > tokenizer_->max_id())
        throw std::invalid_argument("DeepSeek-V4 eos_token_id is outside the tokenizer vocabulary");
    reject_unsupported(cfg);
    Lease lease(active_);
    if (poisoned_.load())
        throw std::runtime_error("DeepSeek-V4 pipeline stream failed in a previous request");
    if (const auto* text = std::get_if<std::string_view>(&request.prefix)) {
        if (explicit_max_new) {
            require_fits(0, cfg.max_new_tokens, config_.max_sequence_length);
            const auto max_prompt =
                static_cast<std::size_t>(config_.max_sequence_length - cfg.max_new_tokens);
            return generate_tokens(tokenizer_->encode(*text, true, max_prompt), cfg);
        }
        if (config_.max_sequence_length < 2)
            throw std::invalid_argument("DeepSeek-V4 max_sequence_length must be at least 2");
        const auto max_prompt = static_cast<std::size_t>(config_.max_sequence_length - 1);
        const auto ids = tokenizer_->encode(*text, true, max_prompt);
        const auto remaining = config_.max_sequence_length - static_cast<std::int32_t>(ids.size());
        cfg.max_new_tokens = std::min(kDefaultMaxNewTokens, remaining);
        return generate_tokens(ids, cfg);
    }
    const auto tokens = std::get<Span<const std::int32_t>>(request.prefix);
    if (explicit_max_new) {
        require_fits(tokens.size(), cfg.max_new_tokens, config_.max_sequence_length);
    } else {
        if (tokens.size() >= static_cast<std::size_t>(config_.max_sequence_length)) {
            throw std::invalid_argument("DeepSeek-V4 prompt leaves no capacity for generation (" +
                                        std::to_string(config_.max_sequence_length) + ")");
        }
        const auto remaining =
            config_.max_sequence_length - static_cast<std::int32_t>(tokens.size());
        cfg.max_new_tokens = std::min(kDefaultMaxNewTokens, remaining);
    }
    return generate_tokens({tokens.begin(), tokens.end()}, cfg);
}

void Pipeline::step_token(std::int32_t token_id, std::int32_t pos, bool read_logits,
                          std::vector<float>& logits) {
    if (token_id < 0 || token_id >= config_.vocab_size)
        throw std::invalid_argument("DeepSeek-V4 token ID is outside vocab_size");
    const auto h = static_cast<std::size_t>(config_.hidden_size);
    const std::uint16_t* row = embeddings_.data() + static_cast<std::size_t>(token_id) * h;
    for (std::int32_t c = 0; c < config_.hc_mult; ++c)
        std::copy_n(row, h, hidden_host_.data() + static_cast<std::size_t>(c) * h);

    const auto top_k = static_cast<std::size_t>(config_.num_experts_per_tok);
    const auto vocab = static_cast<std::size_t>(config_.vocab_size);
    for (std::size_t idx = 0; idx < config_.hash_layers.size(); ++idx) {
        const std::size_t offset = (idx * vocab + static_cast<std::size_t>(token_id)) * top_k;
        std::copy_n(tid2eid_.data() + offset, top_k, hash_host_[idx].data());
    }

    state_->prepare_masks(pos);
    cudaStream_t stream = stages_[0]->stream();
    try {
        for (std::size_t s = 0; s < stages_.size(); ++s) {
            TensorMap inputs;
            if (s == 0) {
                inputs["hidden"] = Tensor{hidden_host_.data(),
                                          {1, config_.hc_mult, config_.hidden_size},
                                          DType::kBFloat16};
            }
            state_->attach_stage_inputs(inputs, config_.stages[s]);
            for (std::size_t hidx = 0; hidx < config_.hash_layers.size(); ++hidx) {
                const std::int32_t layer = config_.hash_layers[hidx];
                if (layer >= config_.stages[s].start_layer && layer < config_.stages[s].end_layer) {
                    inputs[layer_tensor_name("hash_experts", layer)] = Tensor{
                        hash_host_[hidx].data(), {config_.num_experts_per_tok}, DType::kInt32};
                }
            }
            stages_[s]->forward_async(inputs);
            state_->update_stage(*stages_[s], config_.stages[s], pos);
        }
        if (read_logits) {
            void* logits_dev = stages_.back()->device_ptr("logits");
            if (logits_dev == nullptr)
                throw std::runtime_error("DeepSeek-V4 final stage missing logits device buffer");
            logits.resize(vocab);
            if (cudaMemcpyAsync(logits.data(), logits_dev, vocab * sizeof(float),
                                cudaMemcpyDeviceToHost, stream) != cudaSuccess)
                throw std::runtime_error("DeepSeek-V4 logits copy failed");
        }
        if (cudaStreamSynchronize(stream) != cudaSuccess) {
            poisoned_.store(true);
            throw std::runtime_error("DeepSeek-V4 stream sync failed");
        }
    } catch (...) {
        if (cudaStreamSynchronize(stream) != cudaSuccess)
            poisoned_.store(true);
        throw;
    }
}

TextResult Pipeline::generate_tokens(const std::vector<std::int32_t>& input_ids,
                                     const TextGenerationConfig& cfg) {
    if (input_ids.empty())
        throw std::invalid_argument("DeepSeek-V4 requires a non-empty prompt");
    const auto max_new = cfg.max_new_tokens > 0 ? cfg.max_new_tokens : kDefaultMaxNewTokens;
    require_fits(input_ids.size(), max_new, config_.max_sequence_length);

    try {
        state_->reset();
    } catch (...) {
        poisoned_.store(true);
        throw;
    }
    for (auto& stage : stages_)
        stage->reset_execution_context();

    const auto params = sampling_params(cfg);
    auto sampler = create_sampler(params);
    std::vector<float> logits;

    const auto prefill_start = std::chrono::steady_clock::now();
    std::int32_t pos = 0;
    for (std::size_t i = 0; i < input_ids.size(); ++i, ++pos)
        step_token(input_ids[i], pos, i + 1 == input_ids.size(), logits);
    const double prefill_ms = elapsed_ms(prefill_start);

    const auto decode_start = std::chrono::steady_clock::now();
    const std::int32_t sample_vocab = tokenizer_->max_id() + 1;
    std::vector<std::int32_t> generated;
    for (std::int32_t step = 0; step < max_new; ++step) {
        const auto sampled = sampler->sample(logits.data(), sample_vocab, params);
        generated.push_back(sampled.token_id);
        if (sampled.is_eos || step + 1 == max_new)
            break;
        step_token(sampled.token_id, pos, true, logits);
        ++pos;
    }
    const double decode_ms = elapsed_ms(decode_start);
    return TextResult(tokenizer_->decode(generated), generated, prefill_ms, decode_ms);
}

} // namespace trtmc::deepseek_v4
