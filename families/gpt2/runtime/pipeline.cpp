/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/gpt2/runtime/pipeline.h"

#include "families/gpt2/runtime/chat_templates.h"
#include "families/gpt2/runtime/kv_cache.h"
#include "families/gpt2/runtime/tensor_names.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace trtmc {

namespace {

// The next decode step would store one more K/V row. A full cache ends the
// generation, as max_new_tokens does, instead of dropping the prompt's rows.
// A state without a length limit (max_length() < 0) never fills.
bool kv_cache_full(const Gpt2InferenceState& state) {
    const int32_t max_length = state.max_length();
    return max_length >= 0 && state.position() >= max_length;
}

bool contains_boxed_answer(const std::string& text) {
    const std::string marker = "\\boxed{";
    const auto start = text.find(marker);
    if (start == std::string::npos)
        return false;
    return text.find('}', start + marker.size()) != std::string::npos;
}

bool contains_final_answer(const std::string& text) {
    const std::string marker = "Final answer:";
    const auto start = text.find(marker);
    if (start == std::string::npos)
        return false;
    for (std::size_t i = start + marker.size(); i < text.size(); ++i) {
        if (!std::isspace(static_cast<unsigned char>(text[i])))
            return true;
    }
    return false;
}

std::string normalize_generation_mode(std::string mode) {
    std::transform(mode.begin(), mode.end(), mode.begin(),
                   [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    std::replace(mode.begin(), mode.end(), '-', '_');
    return mode;
}

} // namespace

Gpt2TextGenerationPipeline::Gpt2TextGenerationPipeline(std::unique_ptr<ITrtModule> decoder,
                                                       std::unique_ptr<Gpt2InferenceState> state,
                                                       Gpt2TextGenConfig config,
                                                       std::shared_ptr<ITokenizer> tokenizer,
                                                       std::unique_ptr<ITrtModule> prefill,
                                                       std::shared_ptr<void> distributed_owner)
    : distributed_owner_(std::move(distributed_owner)), decoder_(std::move(decoder)),
      prefill_(std::move(prefill)), state_(std::move(state)), config_(std::move(config)),
      tokenizer_(std::move(tokenizer)), logits_output_name_(config_.logits_output_name) {
    if (!decoder_ || !decoder_->ok())
        throw std::runtime_error("Gpt2TextGenerationPipeline: invalid decoder module");
    if (!prefill_ || !prefill_->ok())
        throw std::runtime_error("Gpt2TextGenerationPipeline: invalid prefill module");
    if (!tokenizer_)
        throw std::runtime_error("Gpt2TextGenerationPipeline: invalid tokenizer");
    if (!state_ || !state_->ok()) {
        throw std::runtime_error("Gpt2TextGenerationPipeline: invalid inference state");
    }

    decoder_->enable_cuda_graph();
}

// Encode a prompt, optionally applying a chat template first.
// Deduplicates the leading BOS token that chat templates embed but
// the tokenizer's add_special_tokens may also prepend.
static std::vector<int32_t> encode_prompt(const ITokenizer& tokenizer,
                                          const Gpt2TextGenConfig& config,
                                          const std::string& prompt,
                                          const TextGenerationConfig& cfg) {
    std::string effective = prompt;
    bool templated = false;
    if (cfg.use_chat_template && !config.chat_template_format.empty()) {
        effective =
            gpt2_apply_chat_template(config.chat_template_format, prompt, cfg.enable_thinking);
        templated = true;
    }
    auto ids = tokenizer.encode(effective);
    if (templated && ids.size() >= 2 && config.id_bos >= 0 && ids[0] == config.id_bos &&
        ids[1] == config.id_bos) {
        ids.erase(ids.begin());
    }
    return ids;
}

namespace {

using internal::ConfigField;
using internal::ConfigKind;

Span<const ConfigField> continuation_fields() {
    static const std::vector<ConfigField> fields{
        {"max_new_tokens", ConfigKind::I64, std::int64_t{128}, "Generated token budget"},
        {"temperature", ConfigKind::F64, 1.0, "Sampling temperature"},
        {"top_k", ConfigKind::I64, std::int64_t{1}, "Top-k sampling"},
        {"top_p", ConfigKind::F64, 1.0, "Nucleus sampling"},
        {"min_p", ConfigKind::F64, 0.0, "Minimum relative probability"},
        {"seed", ConfigKind::I64, std::int64_t{-1}, "Sampling seed; -1 is unspecified"},
        {"eos_token_id", ConfigKind::I64, std::int64_t{-1}, "EOS token ID; -1 default"},
        {"generation_mode", ConfigKind::String, std::string_view{"auto"},
         "Autoregressive decoding mode"},
        {"use_chat_template", ConfigKind::Bool, false, "Apply the checkpoint chat template"},
        {"enable_thinking", ConfigKind::Bool, true, "Checkpoint thinking control"},
        {"stop_on_boxed_answer", ConfigKind::Bool, false, "Stop when boxed answer appears"},
        {"stop_check_interval", ConfigKind::I64, std::int64_t{16}, "Interval for stop check"},
    };
    return {fields.data(), fields.size()};
}

} // namespace

std::vector<internal::TaskInstance> Gpt2TextGenerationPipeline::task_bindings() {
    return {internal::bind<internal::ITextContinuation>(*this, continuation_fields())};
}

TextGenerationConfig
Gpt2TextGenerationPipeline::request_config(internal::ConfigView supplied) const {
    const auto fields = continuation_fields();
    internal::validate_config(fields, supplied);
    const auto integer = [&](std::string_view name) {
        const auto value = *internal::config_get<std::int64_t>(supplied, fields, name);
        if (value < std::numeric_limits<std::int32_t>::min() ||
            value > std::numeric_limits<std::int32_t>::max()) {
            throw internal::ConfigError(std::string("gpt2 config integer out of range: ") +
                                        std::string(name));
        }
        return static_cast<std::int32_t>(value);
    };
    const auto number = [&](std::string_view name, double maximum) {
        const auto value = *internal::config_get<double>(supplied, fields, name);
        if (!std::isfinite(value) || value < 0.0 || value > maximum) {
            throw internal::ConfigError(std::string("gpt2 sampling value out of range: ") +
                                        std::string(name));
        }
        return static_cast<float>(value);
    };
    TextGenerationConfig result;
    result.max_new_tokens = integer("max_new_tokens");
    if (result.max_new_tokens <= 0)
        throw internal::ConfigError("gpt2 max_new_tokens must be positive");
    result.top_k = integer("top_k");
    if (result.top_k < 0)
        throw internal::ConfigError("gpt2 top_k must be non-negative");
    result.seed = integer("seed");
    result.eos_token_id = integer("eos_token_id");
    if (result.eos_token_id != -1 &&
        (result.eos_token_id < 0 || result.eos_token_id >= config_.vocab_size)) {
        throw internal::ConfigError("gpt2 eos_token_id out of vocabulary range");
    }
    result.stop_check_interval = integer("stop_check_interval");
    if (result.stop_check_interval < 1)
        throw internal::ConfigError("gpt2 stop_check_interval must be at least 1");
    result.temperature = number("temperature", std::numeric_limits<float>::max());
    result.top_p = number("top_p", 1.0);
    result.min_p = number("min_p", 1.0);
    result.text_generation_mode =
        *internal::config_get<std::string_view>(supplied, fields, "generation_mode");
    if (resolve_generation_mode(result) != "ar")
        throw internal::ConfigError("gpt2 supports only autoregressive generation");
    result.use_chat_template = *internal::config_get<bool>(supplied, fields, "use_chat_template");
    if (result.use_chat_template && config_.chat_template_format.empty()) {
        throw internal::ConfigError("gpt2 chat template requested but none configured");
    }
    result.enable_thinking = *internal::config_get<bool>(supplied, fields, "enable_thinking");
    result.stop_on_boxed_answer =
        *internal::config_get<bool>(supplied, fields, "stop_on_boxed_answer");
    return result;
}

TextResult Gpt2TextGenerationPipeline::run(const internal::TextContinuationRequest& request,
                                           internal::ConfigView config) {
    const auto cfg = request_config(config);
    std::vector<int32_t> input_ids;
    if (const auto* text = std::get_if<std::string_view>(&request.prefix)) {
        input_ids = encode_prompt(*tokenizer_, config_, std::string(*text), cfg);
    } else {
        if (cfg.use_chat_template)
            throw std::invalid_argument("gpt2 token-ID input cannot apply a chat template");
        const auto tokens = std::get<Span<const std::int32_t>>(request.prefix);
        if (tokens.empty() || tokens.size() > static_cast<std::size_t>(config_.prefill_max_length))
            throw std::invalid_argument("gpt2 prefix length is outside the prefill profile");
        if (!tokens.data() ||
            reinterpret_cast<std::uintptr_t>(tokens.data()) % alignof(std::int32_t) != 0)
            throw std::invalid_argument("gpt2 token-ID storage must be aligned and non-null");
        for (std::size_t i = 0; i < tokens.size(); ++i) {
            const auto id = tokens[i];
            if (id < 0 || id >= config_.vocab_size)
                throw std::invalid_argument("token ID out of vocabulary bounds");
        }
        input_ids.assign(tokens.begin(), tokens.end());
    }
    if (input_ids.empty())
        throw std::invalid_argument("gpt2 prompt cannot be empty");
    if (input_ids.size() > static_cast<std::size_t>(config_.prefill_max_length))
        throw std::invalid_argument("gpt2 prompt exceeds the prefill profile");
    // Prefill supplies the first output even when the prefix fills the cache.
    const auto remaining = config_.prefill_max_length - static_cast<int32_t>(input_ids.size());
    const auto max_new = std::min(cfg.max_new_tokens, remaining + 1);

    int32_t eos = (cfg.eos_token_id >= 0) ? cfg.eos_token_id : config_.id_eos;
    auto sp = gpt2_sampling_params_from_config(cfg, eos);
    last_setup_ms_ = 0.0;
    auto timed = generate_from_ids(input_ids, max_new, sp, cfg);

    std::vector<int32_t> new_tokens(timed.token_ids.begin() +
                                        static_cast<std::ptrdiff_t>(input_ids.size()),
                                    timed.token_ids.end());
    std::string decoded_text = tokenizer_->decode(new_tokens);

    auto result = TextResult{std::move(decoded_text), std::move(new_tokens), timed.prefill_ms,
                             timed.decode_ms};
    result.setup_ms = last_setup_ms_;
    return result;
}

TextResult Gpt2TextGenerationPipeline::generate(const std::string& prompt,
                                                const TextGenerationConfig& cfg) {

    auto input_ids = encode_prompt(*tokenizer_, config_, prompt, cfg);
    int32_t max_new = (cfg.max_new_tokens > 0) ? cfg.max_new_tokens : 128;
    int32_t eos = (cfg.eos_token_id >= 0) ? cfg.eos_token_id : config_.id_eos;

    auto sp = gpt2_sampling_params_from_config(cfg, eos);
    last_setup_ms_ = 0.0;
    auto timed = generate_from_ids(input_ids, max_new, sp, cfg);

    // Decode only the NEW tokens (skip input)
    std::vector<int32_t> new_tokens(timed.token_ids.begin() +
                                        static_cast<std::ptrdiff_t>(input_ids.size()),
                                    timed.token_ids.end());
    std::string text = tokenizer_->decode(new_tokens);

    auto result =
        TextResult{std::move(text), std::move(new_tokens), timed.prefill_ms, timed.decode_ms};
    result.setup_ms = last_setup_ms_;
    return result;
}

Gpt2TextGenerationPipeline::GenerationResult
Gpt2TextGenerationPipeline::generate_ids(const std::vector<int32_t>& input_ids,
                                         const TextGenerationConfig& cfg) {
    int32_t max_new = cfg.max_new_tokens; // honour exact value (0 = no generation)
    int32_t eos = (cfg.eos_token_id >= 0) ? cfg.eos_token_id : config_.id_eos;
    auto sp = gpt2_sampling_params_from_config(cfg, eos);
    return GenerationResult{generate_from_ids(input_ids, max_new, sp, cfg).token_ids};
}

namespace {

void require_prefill_kv_pointers(ITrtModule& prefill, const Gpt2TextGenConfig& cfg,
                                 std::vector<const void*>& pk, std::vector<const void*>& pv) {
    pk.resize(static_cast<std::size_t>(cfg.num_layers));
    pv.resize(static_cast<std::size_t>(cfg.num_layers));
    for (int32_t layer = 0; layer < cfg.num_layers; ++layer) {
        const auto index = static_cast<std::size_t>(layer);
        pk[index] = prefill.device_ptr(gpt2_expand_layer_name(cfg.present_k_pattern, layer));
        pv[index] = prefill.device_ptr(gpt2_expand_layer_name(cfg.present_v_pattern, layer));
        if (pk[index] == nullptr || pv[index] == nullptr) {
            throw std::runtime_error(
                "Gpt2TextGenerationPipeline: prefill module is missing K/V output for layer " +
                std::to_string(layer));
        }
    }
}

void require_batched_prefill_contract(ITrtModule& prefill, const Gpt2TextGenConfig& cfg, int32_t sq,
                                      Gpt2InferenceState* state) {
    if (!prefill.ok())
        throw std::runtime_error("Gpt2TextGenerationPipeline: invalid prefill module");
    if (sq <= 0)
        throw std::runtime_error("Gpt2TextGenerationPipeline: prefill requires a non-empty prompt");
    if (cfg.prefill_max_length <= 0 || cfg.num_layers <= 0 || cfg.vocab_size <= 0)
        throw std::runtime_error("Gpt2TextGenerationPipeline: invalid prefill configuration");
    if (sq > cfg.prefill_max_length)
        throw std::runtime_error("Gpt2TextGenerationPipeline: prompt exceeds the prefill profile");
    auto* kv = dynamic_cast<Gpt2KvCache*>(state);
    if (kv == nullptr)
        throw std::runtime_error("Gpt2TextGenerationPipeline: prefill requires Gpt2KvCache");
}

} // namespace

void Gpt2TextGenerationPipeline::run_prefill_batched(const std::vector<int32_t>& input_ids,
                                                     std::vector<float>& logits) {
    const auto sq = static_cast<int32_t>(input_ids.size());
    require_batched_prefill_contract(*prefill_, config_, sq, state_.get());
    auto* kv = static_cast<Gpt2KvCache*>(state_.get());

    // The prefill module shares the same external KV cache buffers as the
    // decode module(s), so we rebind the cache_k/cache_v inputs onto the
    // prefill execution context before running.
    kv->bind_cache_inputs(*prefill_);

    TensorMap inputs;
    Tensor tok_t;
    tok_t.data = const_cast<int32_t*>(input_ids.data());
    tok_t.shape = {static_cast<int64_t>(sq)};
    tok_t.dtype = DType::kInt32;
    inputs[config_.token_id_name] = tok_t;
    state_->prepare_step(inputs, sq);

    TensorMap outputs = prefill_->forward(inputs);
    auto logits_it = outputs.find(config_.logits_output_name);
    if (logits_it == outputs.end())
        throw std::runtime_error("Gpt2TextGenerationPipeline: prefill module has no logits output");

    const auto vocab = static_cast<std::size_t>(config_.vocab_size);
    const auto& lt = logits_it->second;
    if (static_cast<std::size_t>(lt.numel()) < vocab)
        throw std::runtime_error(
            "Gpt2TextGenerationPipeline: prefill logits are smaller than vocabulary");
    logits.resize(vocab);
    const auto offset = static_cast<std::size_t>(lt.numel()) - vocab;
    std::memcpy(logits.data(), static_cast<const float*>(lt.data) + offset, vocab * sizeof(float));

    std::vector<const void*> pk, pv;
    require_prefill_kv_pointers(*prefill_, config_, pk, pv);
    kv->write_prefill_kv(pk, pv, sq);
}

void Gpt2TextGenerationPipeline::prime_decoder_after_batched_prefill(
    const std::vector<int32_t>& input_ids) {
    if (input_ids.empty())
        return;

    ITrtModule& decoder = bind_decoder_for_step();
    if (!decoder.cuda_graph_active())
        return;

    int32_t token_id = input_ids.back();
    TensorMap inputs;
    Tensor token_tensor;
    token_tensor.data = &token_id;
    token_tensor.shape = {1};
    token_tensor.dtype = DType::kInt32;
    inputs[config_.token_id_name] = token_tensor;

    state_->prepare_step(inputs);
    decoder.forward_async(inputs);
    decoder.sync();
}

void Gpt2TextGenerationPipeline::run_prefill(const std::vector<int32_t>& input_ids,
                                             std::vector<float>& logits) {
    run_prefill_batched(input_ids, logits);
    prime_decoder_after_batched_prefill(input_ids);
    state_->mark_prefill_complete();
}

std::string
Gpt2TextGenerationPipeline::resolve_generation_mode(const TextGenerationConfig& cfg) const {
    std::string mode = normalize_generation_mode(cfg.text_generation_mode);
    if (mode.empty() || mode == "auto" || mode == "autoregressive")
        return "ar";
    return mode;
}

void Gpt2TextGenerationPipeline::reset_generation_context() {
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    state_->reset();
    state_bound_ = false;
    decoder_->reset_execution_context();
    prefill_->reset_execution_context();
    last_setup_ms_ = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

Gpt2TextGenerationPipeline::TimedGenResult Gpt2TextGenerationPipeline::generate_from_ids(
    const std::vector<int32_t>& input_ids, int32_t max_new_tokens, const Gpt2SamplingParams& params,
    const TextGenerationConfig& cfg) {
    using Clock = std::chrono::steady_clock;
    if (max_new_tokens == 0 || input_ids.empty())
        return TimedGenResult{input_ids, 0.0, 0.0};

    const std::string mode = resolve_generation_mode(cfg);
    if (mode != "ar")
        throw std::runtime_error("Gpt2TextGenerationPipeline: unsupported generation mode '" +
                                 mode + "'");
    auto active_sampler = create_gpt2_sampler(params);
    active_sampler->reset();

    reset_generation_context();
    state_->set_prompt_length(static_cast<int32_t>(input_ids.size()));

    std::vector<float> logits;
    const auto t0 = Clock::now();
    run_prefill(input_ids, logits);
    const auto t1 = Clock::now();

    std::vector<int32_t> output = input_ids;
    run_decode_loop(active_sampler.get(), params, output, logits, max_new_tokens, cfg,
                    static_cast<int32_t>(input_ids.size()));
    const auto t2 = Clock::now();

    const double prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double decode_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    return TimedGenResult{std::move(output), prefill_ms, decode_ms};
}

bool Gpt2TextGenerationPipeline::should_stop_on_answer(const std::vector<int32_t>& output,
                                                       int32_t prompt_token_count,
                                                       const TextGenerationConfig& cfg,
                                                       int32_t steps, int32_t stop_interval,
                                                       bool is_eos) const {
    if (!cfg.stop_on_boxed_answer || !tokenizer_)
        return false;
    if ((steps % stop_interval) != 0 && !is_eos)
        return false;
    std::vector<int32_t> new_tokens(output.begin() + prompt_token_count, output.end());
    const std::string decoded = tokenizer_->decode(new_tokens);
    return contains_boxed_answer(decoded) || contains_final_answer(decoded);
}

int32_t Gpt2TextGenerationPipeline::run_decode_loop(
    Gpt2ISampler* sampler, const Gpt2SamplingParams& params, std::vector<int32_t>& output,
    std::vector<float>& logits, int32_t max_new_tokens, const TextGenerationConfig& cfg,
    int32_t prompt_token_count) {
    const int32_t vocab_size = static_cast<int32_t>(logits.size());
    const int32_t stop_interval = std::max(cfg.stop_check_interval, 1);
    int32_t steps = 0;
    for (int32_t step = 0; step < max_new_tokens; ++step) {
        const Gpt2SampleResult result = sampler->sample(logits.data(), vocab_size, params);
        output.push_back(result.token_id);
        ++steps;
        if (should_stop_on_answer(output, prompt_token_count, cfg, steps, stop_interval,
                                  result.is_eos))
            break;
        if (result.is_eos || steps == max_new_tokens)
            break;
        if (kv_cache_full(*state_))
            break;
        run_step(result.token_id, logits);
    }
    return steps;
}

ITrtModule& Gpt2TextGenerationPipeline::bind_decoder_for_step() {
    if (!state_bound_) {
        state_->bind_to(*decoder_);
        state_bound_ = true;
    }
    return *decoder_;
}

void Gpt2TextGenerationPipeline::run_step(int32_t token_id, std::vector<float>& logits) {
    TensorMap inputs;

    Tensor token_tensor;
    token_tensor.data = &token_id;
    token_tensor.shape = {1};
    token_tensor.dtype = DType::kInt32;
    inputs[config_.token_id_name] = token_tensor;

    ITrtModule& decoder = bind_decoder_for_step();
    state_->prepare_step(inputs);

    TensorMap outputs = decoder.forward(inputs);

    auto it = outputs.find(logits_output_name_);
    if (it == outputs.end()) {
        throw std::runtime_error("Gpt2TextGenerationPipeline: no '" + logits_output_name_ +
                                 "' output");
    }

    const auto& logits_tensor = it->second;
    auto num_logits = logits_tensor.numel();
    logits.resize(static_cast<std::size_t>(num_logits));
    std::memcpy(logits.data(), logits_tensor.data, num_logits * sizeof(float));

    state_->advance();
}

} // namespace trtmc
