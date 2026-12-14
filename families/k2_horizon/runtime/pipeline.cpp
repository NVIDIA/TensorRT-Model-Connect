/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/k2_horizon/runtime/pipeline.h"

#include "trtmc/internal/config.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <utility>

namespace trtmc {
namespace {
constexpr std::size_t kMaxRawPrefixBytes = 256 * 1024;

std::string normalized_generation_mode(std::string mode) {
    std::transform(mode.begin(), mode.end(), mode.begin(),
                   [](unsigned char value) { return static_cast<char>(std::tolower(value)); });
    std::replace(mode.begin(), mode.end(), '-', '_');
    return mode.empty() ? "auto" : mode;
}

bool has_encoder_controls(const TextGenerationConfig& cfg) {
    return cfg.source_language_token_id >= 0 || cfg.forced_bos_token_id >= 0;
}

bool has_diffusion_controls(const TextGenerationConfig& cfg) {
    return cfg.guidance_scale >= 0.0F || cfg.cfg_scale >= 0.0F || cfg.num_steps >= 0 ||
           cfg.sde_gamma >= 0.0F || cfg.block_length != 0 || cfg.confidence_threshold >= 0.0F;
}

bool has_conditioning_inputs(const TextGenerationConfig& cfg) {
    return !cfg.initial_latents.empty() || !cfg.condition_latents.empty() ||
           !cfg.condition_mask.empty() || !cfg.sampling_steps.empty() || !cfg.sde_noises.empty();
}

bool has_non_text_inputs(const TextGenerationConfig& cfg) {
    return has_encoder_controls(cfg) || has_diffusion_controls(cfg) || has_conditioning_inputs(cfg);
}

using internal::ConfigKind;
const internal::ConfigField fields[] = {
    {"max_new_tokens", ConfigKind::I64, std::int64_t{128},
     "Maximum generated suffix length. Zero returns an empty suffix."},
    {"generation_mode", ConfigKind::String, std::string_view{"auto"},
     "Autoregressive completion: auto, ar or autoregressive."},
    {"eos_token_id", ConfigKind::I64, std::int64_t{-1},
     "Override the checkpoint EOS set. A negative value uses every checkpoint EOS."},
    {"temperature", ConfigKind::F64, 1.0, "Nonnegative temperature. Zero selects greedy decoding."},
    {"top_k", ConfigKind::I64, std::int64_t{1}, "One selects greedy decoding."},
    {"top_p", ConfigKind::F64, 1.0, "Probability in [0,1]. Zero selects greedy decoding."},
    {"min_p", ConfigKind::F64, 0.0, "Compatibility cutoff in [0,1] for the greedy decoder."},
    {"seed", ConfigKind::I64, std::int64_t{-1},
     "Signed 32-bit seed accepted by the deterministic decoder."},
    {"repetition_penalty", ConfigKind::F64, 1.0,
     "Greedy completion supports the neutral penalty of one."},
    {"use_chat_template", ConfigKind::Bool, false, "Plain completion requires false."},
    {"stop_on_boxed_answer", ConfigKind::Bool, false, "Plain completion requires false."},
    {"enable_thinking", ConfigKind::Bool, true, "Compatibility flag for plain completion."},
    {"system_prompt", ConfigKind::String, std::string_view{},
     "Compatibility option. The raw prefix contains only the supplied text."},
};

TextGenerationConfig continuation_config(internal::ConfigView options, int32_t vocabulary,
                                         const std::vector<int32_t>& eos) {
    internal::validate_config(fields, options);
    auto integer = [&](std::string_view key) {
        const auto x = *internal::config_get<std::int64_t>(options, fields, key);
        if (x < INT32_MIN || x > INT32_MAX)
            throw internal::ConfigError(std::string(key) + " exceeds the int32 range");
        return static_cast<int32_t>(x);
    };
    auto number = [&](std::string_view key, double maximum) {
        const auto x = *internal::config_get<double>(options, fields, key);
        if (!(x >= 0 && x <= maximum))
            throw internal::ConfigError(std::string(key) + " exceeds its supported range");
        const auto value = static_cast<float>(x);
        if (x > 0 && value == 0)
            throw internal::ConfigError(std::string(key) + " is too small for float32");
        return value;
    };
    TextGenerationConfig cfg;
    cfg.max_new_tokens = integer("max_new_tokens");
    cfg.eos_token_id = integer("eos_token_id");
    cfg.temperature = number("temperature", std::numeric_limits<float>::max());
    cfg.top_k = integer("top_k");
    cfg.top_p = number("top_p", 1);
    cfg.min_p = number("min_p", 1);
    cfg.seed = integer("seed");
    if (*internal::config_get<double>(options, fields, "repetition_penalty") != 1.0)
        throw internal::ConfigError("K2-Horizon requires the neutral repetition penalty");
    const auto mode = *internal::config_get<std::string_view>(options, fields, "generation_mode");
    if (mode.size() > std::string_view("autoregressive").size())
        throw internal::ConfigError("K2-Horizon requires an autoregressive generation mode");
    cfg.text_generation_mode = mode;
    cfg.use_chat_template = *internal::config_get<bool>(options, fields, "use_chat_template");
    cfg.stop_on_boxed_answer = *internal::config_get<bool>(options, fields, "stop_on_boxed_answer");
    try {
        k2_horizon_validate_generate_config(cfg);
        k2_horizon_validate_sampling_params(k2_horizon_sampling_params_from_config(cfg, eos),
                                            vocabulary);
    } catch (const std::invalid_argument& error) {
        throw internal::ConfigError(error.what());
    }
    return cfg;
}
} // namespace

void k2_horizon_validate_generate_config(const TextGenerationConfig& cfg) {
    if (cfg.max_new_tokens < 0)
        throw std::invalid_argument("K2-Horizon max_new_tokens must be non-negative");
    const std::string mode = normalized_generation_mode(cfg.text_generation_mode);
    if (mode != "auto" && mode != "ar" && mode != "autoregressive") {
        throw std::invalid_argument("K2-Horizon currently supports autoregressive generation only");
    }
    if (cfg.use_chat_template) {
        throw std::invalid_argument(
            "K2-Horizon currently supports plain completion only; chat templates are disabled");
    }
    if (cfg.stop_on_boxed_answer) {
        throw std::invalid_argument(
            "K2-Horizon does not support reasoning-specific answer-stop parsing");
    }
    if (!cfg.lora_adapter_id.empty())
        throw std::invalid_argument("K2-Horizon does not support LoRA adapters");
    if (has_non_text_inputs(cfg)) {
        throw std::invalid_argument(
            "K2-Horizon received generation controls outside its plain-completion contract");
    }
}

static void validate_ids(Span<const int32_t> token_ids, int32_t max_new_tokens,
                         int32_t vocab_size) {
    if (vocab_size <= 0)
        throw std::invalid_argument("K2-Horizon vocabulary size must be positive");
    if (max_new_tokens > 0 && token_ids.empty())
        throw std::invalid_argument("K2-Horizon generation requires a nonempty prompt");
    for (int32_t token_id : token_ids) {
        if (token_id < 0 || token_id >= vocab_size)
            throw std::invalid_argument("K2-Horizon token ID is outside the model vocabulary");
    }
}

void k2_horizon_validate_generation_inputs(const std::vector<int32_t>& token_ids,
                                           int32_t max_new_tokens, int32_t vocab_size) {
    validate_ids({token_ids.data(), token_ids.size()}, max_new_tokens, vocab_size);
}

K2HorizonTextGenerationPipeline::K2HorizonTextGenerationPipeline(
    std::unique_ptr<ITrtModule> decoder, std::unique_ptr<K2HorizonInferenceState> cache,
    K2HorizonTextGenConfig config, std::shared_ptr<ITokenizer> tokenizer,
    std::unique_ptr<ITrtModule> prefill)
    : decoder_(std::move(decoder)), prefill_(std::move(prefill)), cache_(std::move(cache)),
      config_(std::move(config)), tokenizer_(std::move(tokenizer)) {
    if (!decoder_ || !decoder_->ok())
        throw std::runtime_error("K2HorizonTextGenerationPipeline: invalid decoder module");
    if (prefill_) {
        if (!prefill_->ok())
            throw std::runtime_error("K2HorizonTextGenerationPipeline: invalid prefill module");
        const auto max_shape = prefill_->input_profile_shape(
            config_.token_id_name, prefill_->profile_idx(), ProfileShapeSelector::kMax);
        if (max_shape.size() != 1 || max_shape[0] < 1 ||
            max_shape[0] > std::numeric_limits<int32_t>::max()) {
            throw std::runtime_error(
                "K2HorizonTextGenerationPipeline: invalid prefill token profile");
        }
        prefill_chunk_tokens_ = static_cast<int32_t>(max_shape[0]);
    }
    if (!cache_ || !cache_->ok())
        throw std::runtime_error("K2HorizonTextGenerationPipeline: invalid native KV cache");
    if (config_.vocab_size <= 0)
        throw std::invalid_argument("K2HorizonTextGenerationPipeline: invalid vocabulary size");
    if (config_.enable_cuda_graph)
        decoder_->enable_cuda_graph();
}

std::vector<internal::TaskInstance> K2HorizonTextGenerationPipeline::task_bindings() {
    return {internal::bind<internal::ITextContinuation>(*this, fields)};
}

TextResult K2HorizonTextGenerationPipeline::run(const internal::TextContinuationRequest& request,
                                                internal::ConfigView options) {
    const auto cfg = continuation_config(options, config_.vocab_size, config_.eos_token_ids);
    if (const auto* text = std::get_if<std::string_view>(&request.prefix)) {
        if (text->size() > kMaxRawPrefixBytes)
            throw std::invalid_argument("K2-Horizon raw prefix exceeds 256 KiB");
        if (!text->empty() && !text->data())
            throw std::invalid_argument("K2-Horizon UTF-8 prefix has no storage");
        return generate(std::string(*text), cfg);
    }
    const auto ids = std::get<Span<const int32_t>>(request.prefix);
    if (!ids.empty() &&
        (!ids.data() || reinterpret_cast<std::uintptr_t>(ids.data()) % alignof(int32_t) ||
         ids.size() > static_cast<std::size_t>(PTRDIFF_MAX) / sizeof(int32_t)))
        throw std::invalid_argument("K2-Horizon token prefix requires aligned int32 storage");
    return continuation(ids, cfg);
}

TextResult K2HorizonTextGenerationPipeline::generate(const std::string& prompt,
                                                     const TextGenerationConfig& cfg) {
    k2_horizon_validate_generate_config(cfg);
    if (!tokenizer_)
        throw std::runtime_error("K2HorizonTextGenerationPipeline: no tokenizer configured");

    const auto input_ids = tokenizer_->encode(prompt);
    return continuation({input_ids.data(), input_ids.size()}, cfg);
}

TextResult K2HorizonTextGenerationPipeline::continuation(Span<const int32_t> input_ids,
                                                         const TextGenerationConfig& cfg) {
    if (!tokenizer_)
        throw std::runtime_error("K2-Horizon requires its decoder tokenizer");
    const auto params = k2_horizon_sampling_params_from_config(cfg, config_.eos_token_ids);
    const std::lock_guard lock(generation_mutex_);
    last_setup_ms_ = 0.0;
    auto timed = generate_from_ids(input_ids, cfg.max_new_tokens, params, cfg);
    auto text = tokenizer_->decode(timed.token_ids);
    auto result =
        TextResult{std::move(text), std::move(timed.token_ids), timed.prefill_ms, timed.decode_ms};
    result.setup_ms = last_setup_ms_;
    return result;
}

K2HorizonTextGenerationPipeline::GenerationResult
K2HorizonTextGenerationPipeline::generate_ids(const std::vector<int32_t>& input_ids,
                                              const TextGenerationConfig& cfg) {
    k2_horizon_validate_generate_config(cfg);
    const auto params = k2_horizon_sampling_params_from_config(cfg, config_.eos_token_ids);
    const std::lock_guard lock(generation_mutex_);
    auto timed =
        generate_from_ids({input_ids.data(), input_ids.size()}, cfg.max_new_tokens, params, cfg);
    GenerationResult result{input_ids};
    result.token_ids.insert(result.token_ids.end(), timed.token_ids.begin(), timed.token_ids.end());
    return result;
}

K2HorizonTextGenerationPipeline::TimedGenResult K2HorizonTextGenerationPipeline::generate_from_ids(
    Span<const int32_t> input_ids, int32_t max_new_tokens, const K2HorizonSamplingParams& params,
    const TextGenerationConfig& cfg) {
    k2_horizon_validate_generate_config(cfg);
    k2_horizon_validate_sampling_params(params, config_.vocab_size);

    const auto capacity = static_cast<std::size_t>(cache_->max_length());
    if (max_new_tokens > 0 &&
        (input_ids.size() > capacity ||
         static_cast<std::size_t>(max_new_tokens) > capacity - input_ids.size()))
        throw internal::ConfigError(
            "K2-Horizon prompt and generation exceed the fixed KV cache capacity");
    validate_ids(input_ids, max_new_tokens, config_.vocab_size);
    if (max_new_tokens == 0)
        return {};
    auto active_sampler = create_k2_horizon_sampler(params);
    active_sampler->reset();
    reset_generation_context();
    std::vector<float> logits;
    const auto prefill_start = std::chrono::steady_clock::now();
    run_prefill(input_ids, logits);
    const auto prefill_end = std::chrono::steady_clock::now();

    std::vector<int32_t> output;
    const auto decode_start = std::chrono::steady_clock::now();
    run_decode_loop(*active_sampler, params, output, logits, max_new_tokens);
    const auto decode_end = std::chrono::steady_clock::now();

    return TimedGenResult{
        std::move(output),
        std::chrono::duration<double, std::milli>(prefill_end - prefill_start).count(),
        std::chrono::duration<double, std::milli>(decode_end - decode_start).count()};
}

void K2HorizonTextGenerationPipeline::reset_generation_context() {
    const auto start = std::chrono::steady_clock::now();
    cache_->reset();
    decoder_->reset_execution_context();
    cache_->bind_to(*decoder_);
    if (prefill_) {
        prefill_->reset_execution_context();
        cache_->bind_to(*prefill_);
    }
    last_setup_ms_ =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

void K2HorizonTextGenerationPipeline::run_step(int32_t token_id, std::vector<float>& logits) {
    TensorMap inputs;
    inputs[config_.token_id_name] = Tensor{&token_id, {1}, DType::kInt32};
    cache_->prepare_step(inputs);

    read_logits(decoder_->forward(inputs), logits);
    cache_->advance();
}

void K2HorizonTextGenerationPipeline::run_prefill(Span<const int32_t> input_ids,
                                                  std::vector<float>& logits) {
    if (!prefill_) {
        for (int32_t token_id : input_ids)
            run_step(token_id, logits);
        return;
    }
    // Both contexts alias the same native KV buffers, so the decoder continues
    // from the rows each prefill chunk wrote.
    const auto total = static_cast<int32_t>(input_ids.size());
    for (int32_t start = 0; start < total;) {
        const int32_t count = std::min(prefill_chunk_tokens_, total - start);
        run_prefill_chunk(input_ids.data() + start, count, logits);
        start += count;
    }
}

void K2HorizonTextGenerationPipeline::run_prefill_chunk(const int32_t* token_ids, int32_t count,
                                                        std::vector<float>& logits) {
    TensorMap inputs;
    inputs[config_.token_id_name] =
        Tensor{const_cast<int32_t*>(token_ids), {static_cast<int64_t>(count)}, DType::kInt32};
    cache_->prepare_step(inputs, count);
    read_logits(prefill_->forward(inputs), logits);
    cache_->advance(count);
}

void K2HorizonTextGenerationPipeline::read_logits(const TensorMap& outputs,
                                                  std::vector<float>& logits) const {
    const auto found = outputs.find(config_.logits_output_name);
    if (found == outputs.end()) {
        throw std::runtime_error("K2HorizonTextGenerationPipeline: logits output is missing");
    }
    const auto count = static_cast<std::size_t>(config_.vocab_size);
    if (!found->second.data || found->second.dtype != DType::kFloat32 ||
        found->second.shape != std::vector<int64_t>{1, config_.vocab_size})
        throw std::runtime_error("K2-Horizon logits must be a float32 row of vocabulary size");
    logits.resize(count);
    std::memcpy(logits.data(), found->second.data, count * sizeof(float));
}

int32_t K2HorizonTextGenerationPipeline::run_decode_loop(K2HorizonISampler& sampler,
                                                         const K2HorizonSamplingParams& params,
                                                         std::vector<int32_t>& output,
                                                         std::vector<float>& logits,
                                                         int32_t max_new_tokens) {
    const auto start = std::chrono::steady_clock::now();
    int32_t steps = 0;
    for (int32_t step = 0; step < max_new_tokens; ++step) {
        const auto sampled = sampler.sample(logits.data(), config_.vocab_size, params);
        if (sampled.token_id < 0 || sampled.token_id >= config_.vocab_size)
            throw std::runtime_error("K2-Horizon sampler returned an out-of-range token ID");
        output.push_back(sampled.token_id);
        ++steps;
        if (sampled.is_eos || k2_horizon_is_eos_token(params, sampled.token_id))
            break;
        if (step + 1 < max_new_tokens)
            run_step(sampled.token_id, logits);
    }
    const auto elapsed =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    log_decode_summary(steps, elapsed);
    return steps;
}

void K2HorizonTextGenerationPipeline::log_decode_summary(int32_t steps, double milliseconds) const {
    if (!config_.log_runtime_stats || steps <= 0)
        return;
    const double tokens_per_second = milliseconds > 0.0 ? steps * 1000.0 / milliseconds : 0.0;
    std::cerr << "[trtmc] K2-Horizon decode: " << steps << " tokens, " << milliseconds << " ms, "
              << tokens_per_second << " tok/s"
              << (decoder_->cuda_graph_active() ? " [CUDA Graph ON]" : "") << '\n';
}

} // namespace trtmc
