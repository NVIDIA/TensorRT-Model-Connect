/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/gpt_oss/runtime/pipeline.h"

#include "families/gpt_oss/runtime/chat_templates.h"
#include "families/gpt_oss/runtime/kv_cache.h"
#include "families/gpt_oss/runtime/task_config.h"
#include "families/gpt_oss/runtime/tensor_names.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace trtmc {

namespace {
constexpr std::size_t kMaxRawPrefixBytes = 256 * 1024;

// The next decode step would store one more K/V row. A full cache ends the
// generation, as max_new_tokens does, instead of dropping the prompt's rows.
// A state without a length limit (max_length() < 0) never fills.
bool kv_cache_full(const GptOssInferenceState& state) {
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

GptOssTextGenerationPipeline::GptOssTextGenerationPipeline(
    std::unique_ptr<ITrtModule> decoder, std::unique_ptr<GptOssInferenceState> state,
    GptOssTextGenConfig config, std::shared_ptr<ITokenizer> tokenizer,
    std::unique_ptr<ITrtModule> prefill, std::shared_ptr<void> distributed_owner)
    : distributed_owner_(std::move(distributed_owner)), decoder_(std::move(decoder)),
      prefill_(std::move(prefill)), state_(std::move(state)), config_(std::move(config)),
      tokenizer_(std::move(tokenizer)), logits_output_name_(config_.logits_output_name) {
    if (!decoder_ || !decoder_->ok())
        throw std::runtime_error("GptOssTextGenerationPipeline: invalid decoder module");
    if (prefill_ && !prefill_->ok())
        throw std::runtime_error("GptOssTextGenerationPipeline: invalid prefill module");
    if (!tokenizer_)
        throw std::runtime_error("GptOssTextGenerationPipeline: invalid tokenizer");
    if (!state_ || !state_->ok()) {
        throw std::runtime_error("GptOssTextGenerationPipeline: invalid inference state");
    }

    decoder_->enable_cuda_graph();
}

// Encode a prompt, optionally applying a chat template first.
// Deduplicates the leading BOS token that chat templates embed but
// the tokenizer's add_special_tokens may also prepend.
static std::vector<int32_t> encode_prompt(const ITokenizer& tokenizer,
                                          const GptOssTextGenConfig& config,
                                          const std::string& prompt,
                                          const TextGenerationConfig& cfg) {
    std::string effective = prompt;
    bool templated = false;
    if (cfg.use_chat_template && !config.chat_template_format.empty()) {
        effective =
            gpt_oss_apply_chat_template(config.chat_template_format, prompt, cfg.enable_thinking);
        templated = true;
    }
    auto ids = tokenizer.encode(effective);
    if (templated && ids.size() >= 2 && config.id_bos >= 0 && ids[0] == config.id_bos &&
        ids[1] == config.id_bos) {
        ids.erase(ids.begin());
    }
    return ids;
}

std::vector<internal::TaskInstance> GptOssTextGenerationPipeline::task_bindings() {
    return {internal::bind<internal::ITextContinuation>(*this, gpt_oss::fields)};
}

TextResult GptOssTextGenerationPipeline::run(const internal::TextContinuationRequest& request,
                                             internal::ConfigView config) {
    auto controls = gpt_oss::generation_config(config, config_.vocab_size);
    if (resolve_generation_mode(controls) != "ar")
        throw internal::ConfigError("gpt_oss supports only autoregressive generation");
    if (const auto* text = std::get_if<std::string_view>(&request.prefix)) {
        if (text->size() > kMaxRawPrefixBytes)
            throw std::invalid_argument("gpt_oss raw prefix exceeds 256 KiB");
        if (!text->empty() && !text->data())
            throw std::invalid_argument("gpt_oss text storage is missing");
        return generate(std::string(*text), controls);
    }
    const auto ids = std::get<Span<const int32_t>>(request.prefix);
    if (controls.use_chat_template)
        throw internal::ConfigError("gpt_oss cannot apply a text template to preframed token IDs");
    if (ids.size() > static_cast<std::size_t>(config_.prefill_max_length) ||
        (!ids.empty() &&
         (!ids.data() || reinterpret_cast<std::uintptr_t>(ids.data()) % alignof(int32_t))))
        throw std::invalid_argument("gpt_oss invalid prefix token storage or length");
    if (ids.empty())
        return {};
    return continue_ids({ids.begin(), ids.end()}, controls);
}

TextResult GptOssTextGenerationPipeline::generate(const std::string& prompt,
                                                  const TextGenerationConfig& cfg) {
    return continue_ids(encode_prompt(*tokenizer_, config_, prompt, cfg), cfg);
}

TextResult GptOssTextGenerationPipeline::continue_ids(const std::vector<int32_t>& input_ids,
                                                      const TextGenerationConfig& cfg) {
    if (input_ids.size() > static_cast<std::size_t>(config_.prefill_max_length) ||
        std::any_of(input_ids.begin(), input_ids.end(),
                    [this](auto id) { return id < 0 || id >= config_.vocab_size; }))
        throw std::invalid_argument("gpt_oss token prefix exceeds the profile or vocabulary");
    int32_t max_new = (cfg.max_new_tokens > 0) ? cfg.max_new_tokens : 128;
    int32_t eos = (cfg.eos_token_id >= 0) ? cfg.eos_token_id : config_.id_eos;

    auto sp = gpt_oss_sampling_params_from_config(cfg, eos, config_.id_eos_ids);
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

GptOssTextGenerationPipeline::GenerationResult
GptOssTextGenerationPipeline::generate_ids(const std::vector<int32_t>& input_ids,
                                           const TextGenerationConfig& cfg) {
    int32_t max_new = cfg.max_new_tokens; // honour exact value (0 = no generation)
    int32_t eos = (cfg.eos_token_id >= 0) ? cfg.eos_token_id : config_.id_eos;
    auto sp = gpt_oss_sampling_params_from_config(cfg, eos, config_.id_eos_ids);
    return GenerationResult{generate_from_ids(input_ids, max_new, sp, cfg).token_ids};
}

namespace {

void require_prefill_kv_pointers(ITrtModule& prefill, const GptOssTextGenConfig& cfg,
                                 std::vector<const void*>& pk, std::vector<const void*>& pv) {
    pk.resize(static_cast<std::size_t>(cfg.num_layers));
    pv.resize(static_cast<std::size_t>(cfg.num_layers));
    for (int32_t layer = 0; layer < cfg.num_layers; ++layer) {
        const auto index = static_cast<std::size_t>(layer);
        pk[index] = prefill.device_ptr(gpt_oss_expand_layer_name(cfg.present_k_pattern, layer));
        pv[index] = prefill.device_ptr(gpt_oss_expand_layer_name(cfg.present_v_pattern, layer));
        if (pk[index] == nullptr || pv[index] == nullptr) {
            throw std::runtime_error(
                "GptOssTextGenerationPipeline: prefill module is missing K/V output for layer " +
                std::to_string(layer));
        }
    }
}

void require_batched_prefill_contract(ITrtModule& prefill, const GptOssTextGenConfig& cfg,
                                      int32_t sq, GptOssInferenceState* state) {
    if (!prefill.ok())
        throw std::runtime_error("GptOssTextGenerationPipeline: invalid prefill module");
    if (sq <= 0)
        throw std::runtime_error(
            "GptOssTextGenerationPipeline: prefill requires a non-empty prompt");
    if (cfg.prefill_max_length <= 0 || cfg.num_layers <= 0 || cfg.vocab_size <= 0)
        throw std::runtime_error("GptOssTextGenerationPipeline: invalid prefill configuration");
    if (sq > cfg.prefill_max_length)
        throw std::runtime_error(
            "GptOssTextGenerationPipeline: prompt exceeds the prefill profile");
    auto* kv = dynamic_cast<GptOssKvCache*>(state);
    if (kv == nullptr)
        throw std::runtime_error("GptOssTextGenerationPipeline: prefill requires GptOssKvCache");
}

} // namespace

void GptOssTextGenerationPipeline::run_prefill_batched(const std::vector<int32_t>& input_ids,
                                                       std::vector<float>& logits) {
    const auto sq = static_cast<int32_t>(input_ids.size());
    require_batched_prefill_contract(*prefill_, config_, sq, state_.get());
    auto* kv = static_cast<GptOssKvCache*>(state_.get());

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
        throw std::runtime_error(
            "GptOssTextGenerationPipeline: prefill module has no logits output");

    const auto& result = logits_it->second;
    if (!result.data || result.dtype != DType::kFloat32 ||
        reinterpret_cast<std::uintptr_t>(result.data) % alignof(float) ||
        result.shape.size() != 2 || result.shape[1] != config_.vocab_size ||
        (result.shape[0] != 1 && result.shape[0] != sq))
        throw std::runtime_error("gpt_oss invalid prefill logits shape, storage, or dtype");
    const auto offset = static_cast<std::size_t>(result.shape[0] - 1) * config_.vocab_size;
    const auto* last = static_cast<const float*>(result.data) + offset;
    logits.assign(last, last + config_.vocab_size);

    std::vector<const void*> pk, pv;
    kv->check_prefill_outputs(*prefill_, sq);
    require_prefill_kv_pointers(*prefill_, config_, pk, pv);
    kv->write_prefill_kv(pk, pv, sq);
}

void GptOssTextGenerationPipeline::prime_decoder_after_batched_prefill(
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

void GptOssTextGenerationPipeline::run_prefill(const std::vector<int32_t>& input_ids,
                                               std::vector<float>& logits) {
    if (prefill_) {
        run_prefill_batched(input_ids, logits);
        prime_decoder_after_batched_prefill(input_ids);
    } else {
        for (const int32_t token : input_ids)
            run_step(token, logits);
    }
    state_->mark_prefill_complete();
}

std::string
GptOssTextGenerationPipeline::resolve_generation_mode(const TextGenerationConfig& cfg) const {
    std::string mode = normalize_generation_mode(cfg.text_generation_mode);
    if (mode.empty() || mode == "auto" || mode == "autoregressive")
        return "ar";
    return mode;
}

void GptOssTextGenerationPipeline::reset_generation_context() {
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    state_->reset();
    state_bound_ = false;
    decoder_->reset_execution_context();
    if (prefill_)
        prefill_->reset_execution_context();
    last_setup_ms_ = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

GptOssTextGenerationPipeline::TimedGenResult GptOssTextGenerationPipeline::generate_from_ids(
    const std::vector<int32_t>& input_ids, int32_t max_new_tokens,
    const GptOssSamplingParams& params, const TextGenerationConfig& cfg) {
    using Clock = std::chrono::steady_clock;
    if (max_new_tokens == 0 || input_ids.empty())
        return TimedGenResult{input_ids, 0.0, 0.0};

    const std::string mode = resolve_generation_mode(cfg);
    if (mode != "ar")
        throw std::runtime_error("GptOssTextGenerationPipeline: unsupported generation mode '" +
                                 mode + "'");
    auto active_sampler = create_gpt_oss_sampler(params);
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

bool GptOssTextGenerationPipeline::should_stop_on_answer(const std::vector<int32_t>& output,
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

int32_t GptOssTextGenerationPipeline::run_decode_loop(
    GptOssISampler* sampler, const GptOssSamplingParams& params, std::vector<int32_t>& output,
    std::vector<float>& logits, int32_t max_new_tokens, const TextGenerationConfig& cfg,
    int32_t prompt_token_count) {
    const int32_t vocab_size = static_cast<int32_t>(logits.size());
    const int32_t stop_interval = std::max(cfg.stop_check_interval, 1);
    int32_t steps = 0;
    for (int32_t step = 0; step < max_new_tokens; ++step) {
        const GptOssSampleResult result = sampler->sample(logits.data(), vocab_size, params);
        output.push_back(result.token_id);
        ++steps;
        if (should_stop_on_answer(output, prompt_token_count, cfg, steps, stop_interval,
                                  result.is_eos))
            break;
        if (result.is_eos)
            break;
        if (kv_cache_full(*state_))
            break;
        run_step(result.token_id, logits);
    }
    return steps;
}

ITrtModule& GptOssTextGenerationPipeline::bind_decoder_for_step() {
    if (!state_bound_) {
        state_->bind_to(*decoder_);
        state_bound_ = true;
    }
    return *decoder_;
}

void GptOssTextGenerationPipeline::run_step(int32_t token_id, std::vector<float>& logits) {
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
        throw std::runtime_error("GptOssTextGenerationPipeline: no '" + logits_output_name_ +
                                 "' output");
    }

    const auto& result = it->second;
    if (!result.data || result.dtype != DType::kFloat32 ||
        reinterpret_cast<std::uintptr_t>(result.data) % alignof(float) ||
        result.shape != std::vector<int64_t>({1, config_.vocab_size}))
        throw std::runtime_error("gpt_oss invalid decode logits shape, storage, or dtype");
    const auto* scores = static_cast<const float*>(result.data);
    logits.assign(scores, scores + config_.vocab_size);

    state_->advance();
}

} // namespace trtmc
