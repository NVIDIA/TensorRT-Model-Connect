/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/minicpm5_moe/runtime/pipeline.h"

#include "families/minicpm5_moe/runtime/chat_templates.h"
#include "families/minicpm5_moe/runtime/kv_cache.h"
#include "families/minicpm5_moe/runtime/tensor_names.h"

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

// The next decode step would store one more K/V row. A full cache ends the
// generation, as max_new_tokens does, instead of dropping the prompt's rows.
// A state without a length limit (max_length() < 0) never fills.
bool kv_cache_full(const MiniCPM5MoeInferenceState& state) {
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

MiniCPM5MoeTextGenerationPipeline::MiniCPM5MoeTextGenerationPipeline(
    std::unique_ptr<ITrtModule> decoder, std::unique_ptr<MiniCPM5MoeInferenceState> state,
    MiniCPM5MoeTextGenConfig config, std::shared_ptr<ITokenizer> tokenizer,
    std::unique_ptr<ITrtModule> prefill, std::shared_ptr<void> distributed_owner)
    : distributed_owner_(std::move(distributed_owner)), decoder_(std::move(decoder)),
      prefill_(std::move(prefill)), state_(std::move(state)), config_(std::move(config)),
      tokenizer_(std::move(tokenizer)), logits_output_name_(config_.logits_output_name) {
    if (!decoder_ || !decoder_->ok())
        throw std::runtime_error("MiniCPM5MoeTextGenerationPipeline: invalid decoder module");
    if (prefill_ && !prefill_->ok())
        throw std::runtime_error("MiniCPM5MoeTextGenerationPipeline: invalid prefill module");
    if (!tokenizer_)
        throw std::runtime_error("MiniCPM5MoeTextGenerationPipeline: invalid tokenizer");
    if (!state_ || !state_->ok()) {
        throw std::runtime_error("MiniCPM5MoeTextGenerationPipeline: invalid inference state");
    }

    decoder_->enable_cuda_graph();
}

// Encode a prompt, optionally applying a chat template first.
// Deduplicates the leading BOS token that chat templates embed but
// the tokenizer's add_special_tokens may also prepend.
static std::vector<int32_t> encode_prompt(const ITokenizer& tokenizer,
                                          const MiniCPM5MoeTextGenConfig& config,
                                          const std::string& prompt,
                                          const TextGenerationConfig& cfg) {
    std::string effective = prompt;
    bool templated = false;
    if (cfg.use_chat_template && !config.chat_template_format.empty()) {
        effective = minicpm5_moe_apply_chat_template(config.chat_template_format, prompt,
                                                     cfg.enable_thinking);
        templated = true;
    }
    auto ids = tokenizer.encode(effective);
    if (templated && ids.size() >= 2 && config.id_bos >= 0 && ids[0] == config.id_bos &&
        ids[1] == config.id_bos) {
        ids.erase(ids.begin());
    }
    return ids;
}

TextResult MiniCPM5MoeTextGenerationPipeline::generate(const std::string& prompt,
                                                       const TextGenerationConfig& cfg) {

    auto input_ids = encode_prompt(*tokenizer_, config_, prompt, cfg);
    int32_t max_new = (cfg.max_new_tokens > 0) ? cfg.max_new_tokens : 128;
    int32_t eos = (cfg.eos_token_id >= 0) ? cfg.eos_token_id : config_.id_eos;

    auto sp = minicpm5_moe_sampling_params_from_config(cfg, eos);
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

MiniCPM5MoeTextGenerationPipeline::GenerationResult
MiniCPM5MoeTextGenerationPipeline::generate_ids(const std::vector<int32_t>& input_ids,
                                                const TextGenerationConfig& cfg) {
    int32_t max_new = cfg.max_new_tokens; // honour exact value (0 = no generation)
    int32_t eos = (cfg.eos_token_id >= 0) ? cfg.eos_token_id : config_.id_eos;
    auto sp = minicpm5_moe_sampling_params_from_config(cfg, eos);
    return GenerationResult{generate_from_ids(input_ids, max_new, sp, cfg).token_ids};
}

namespace {

void require_prefill_kv_pointers(ITrtModule& prefill, const MiniCPM5MoeTextGenConfig& cfg,
                                 std::vector<const void*>& pk, std::vector<const void*>& pv) {
    pk.resize(static_cast<std::size_t>(cfg.num_layers));
    pv.resize(static_cast<std::size_t>(cfg.num_layers));
    for (int32_t layer = 0; layer < cfg.num_layers; ++layer) {
        const auto index = static_cast<std::size_t>(layer);
        pk[index] =
            prefill.device_ptr(minicpm5_moe_expand_layer_name(cfg.present_k_pattern, layer));
        pv[index] =
            prefill.device_ptr(minicpm5_moe_expand_layer_name(cfg.present_v_pattern, layer));
        if (pk[index] == nullptr || pv[index] == nullptr) {
            throw std::runtime_error("MiniCPM5MoeTextGenerationPipeline: prefill module is missing "
                                     "K/V output for layer " +
                                     std::to_string(layer));
        }
    }
}

void require_batched_prefill_contract(ITrtModule& prefill, const MiniCPM5MoeTextGenConfig& cfg,
                                      int32_t sq, MiniCPM5MoeInferenceState* state) {
    if (!prefill.ok())
        throw std::runtime_error("MiniCPM5MoeTextGenerationPipeline: invalid prefill module");
    if (sq <= 0)
        throw std::runtime_error(
            "MiniCPM5MoeTextGenerationPipeline: prefill requires a non-empty prompt");
    if (cfg.prefill_max_length <= 0 || cfg.num_layers <= 0 || cfg.vocab_size <= 0)
        throw std::runtime_error(
            "MiniCPM5MoeTextGenerationPipeline: invalid prefill configuration");
    auto* kv = dynamic_cast<MiniCPM5MoeKvCache*>(state);
    if (kv == nullptr)
        throw std::runtime_error(
            "MiniCPM5MoeTextGenerationPipeline: prefill requires MiniCPM5MoeKvCache");
    if (sq > kv->max_length())
        throw std::runtime_error("MiniCPM5MoeTextGenerationPipeline: prompt exceeds the KV cache");
}

} // namespace

void MiniCPM5MoeTextGenerationPipeline::run_prefill_batched(const std::vector<int32_t>& input_ids,
                                                            std::vector<float>& logits) {
    const auto total = static_cast<int32_t>(input_ids.size());
    require_batched_prefill_contract(*prefill_, config_, total, state_.get());
    auto* kv = static_cast<MiniCPM5MoeKvCache*>(state_.get());

    // The prefill module shares the same external KV cache buffers as the
    // decode module(s), so we rebind the cache_k/cache_v inputs onto the
    // prefill execution context before running.
    kv->bind_cache_inputs(*prefill_);

    // Feed the prompt in chunks of at most prefill_max_length rows. Each chunk
    // attends to the rows already committed to the cache, then appends its own.
    std::vector<const void*> pk, pv;
    for (int32_t start = 0; start < total; start += config_.prefill_max_length) {
        const int32_t sq = std::min(config_.prefill_max_length, total - start);
        TensorMap inputs;
        Tensor tok_t;
        tok_t.data = const_cast<int32_t*>(input_ids.data() + start);
        tok_t.shape = {static_cast<int64_t>(sq)};
        tok_t.dtype = DType::kInt32;
        inputs[config_.token_id_name] = tok_t;
        state_->prepare_step(inputs, sq);

        TensorMap outputs = prefill_->forward(inputs);
        require_prefill_kv_pointers(*prefill_, config_, pk, pv);
        kv->append_prefill_kv(pk, pv, sq);
        if (start + sq < total)
            continue;

        auto logits_it = outputs.find(config_.logits_output_name);
        if (logits_it == outputs.end())
            throw std::runtime_error(
                "MiniCPM5MoeTextGenerationPipeline: prefill module has no logits output");
        const auto vocab = static_cast<std::size_t>(config_.vocab_size);
        const auto& lt = logits_it->second;
        if (static_cast<std::size_t>(lt.numel()) < vocab)
            throw std::runtime_error(
                "MiniCPM5MoeTextGenerationPipeline: prefill logits are smaller than vocabulary");
        logits.resize(vocab);
        const auto offset = static_cast<std::size_t>(lt.numel()) - vocab;
        std::memcpy(logits.data(), static_cast<const float*>(lt.data) + offset,
                    vocab * sizeof(float));
    }
}

void MiniCPM5MoeTextGenerationPipeline::prime_decoder_after_batched_prefill(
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

void MiniCPM5MoeTextGenerationPipeline::run_prefill(const std::vector<int32_t>& input_ids,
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
MiniCPM5MoeTextGenerationPipeline::resolve_generation_mode(const TextGenerationConfig& cfg) const {
    std::string mode = normalize_generation_mode(cfg.text_generation_mode);
    if (mode.empty() || mode == "auto" || mode == "autoregressive")
        return "ar";
    return mode;
}

void MiniCPM5MoeTextGenerationPipeline::reset_generation_context() {
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    state_->reset();
    state_bound_ = false;
    decoder_->reset_execution_context();
    if (prefill_)
        prefill_->reset_execution_context();
    last_setup_ms_ = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

MiniCPM5MoeTextGenerationPipeline::TimedGenResult
MiniCPM5MoeTextGenerationPipeline::generate_from_ids(const std::vector<int32_t>& input_ids,
                                                     int32_t max_new_tokens,
                                                     const MiniCPM5MoeSamplingParams& params,
                                                     const TextGenerationConfig& cfg) {
    using Clock = std::chrono::steady_clock;
    if (max_new_tokens == 0 || input_ids.empty())
        return TimedGenResult{input_ids, 0.0, 0.0};

    const std::string mode = resolve_generation_mode(cfg);
    if (mode != "ar")
        throw std::runtime_error(
            "MiniCPM5MoeTextGenerationPipeline: unsupported generation mode '" + mode + "'");
    auto active_sampler = create_minicpm5_moe_sampler(params);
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

bool MiniCPM5MoeTextGenerationPipeline::should_stop_on_answer(const std::vector<int32_t>& output,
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

int32_t MiniCPM5MoeTextGenerationPipeline::run_decode_loop(
    MiniCPM5MoeISampler* sampler, const MiniCPM5MoeSamplingParams& params,
    std::vector<int32_t>& output, std::vector<float>& logits, int32_t max_new_tokens,
    const TextGenerationConfig& cfg, int32_t prompt_token_count) {
    const int32_t vocab_size = static_cast<int32_t>(logits.size());
    const int32_t stop_interval = std::max(cfg.stop_check_interval, 1);
    int32_t steps = 0;
    for (int32_t step = 0; step < max_new_tokens; ++step) {
        const MiniCPM5MoeSampleResult result = sampler->sample(logits.data(), vocab_size, params);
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

ITrtModule& MiniCPM5MoeTextGenerationPipeline::bind_decoder_for_step() {
    if (!state_bound_) {
        state_->bind_to(*decoder_);
        state_bound_ = true;
    }
    return *decoder_;
}

void MiniCPM5MoeTextGenerationPipeline::run_step(int32_t token_id, std::vector<float>& logits) {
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
        throw std::runtime_error("MiniCPM5MoeTextGenerationPipeline: no '" + logits_output_name_ +
                                 "' output");
    }

    const auto& logits_tensor = it->second;
    auto num_logits = logits_tensor.numel();
    logits.resize(static_cast<std::size_t>(num_logits));
    std::memcpy(logits.data(), logits_tensor.data, num_logits * sizeof(float));

    state_->advance();
}

MiniCPM5MoeTextGenerationPipeline::LogitsTrace
MiniCPM5MoeTextGenerationPipeline::trace_logits(const std::string& prompt,
                                                const TextGenerationConfig& cfg) {
    const auto input_ids = encode_prompt(*tokenizer_, config_, prompt, cfg);
    if (input_ids.empty())
        throw std::invalid_argument("MiniCPM5 MoE logits trace requires a non-empty prompt");
    const int32_t max_new_tokens = std::max(cfg.max_new_tokens, 0);
    if (input_ids.size() + static_cast<std::size_t>(max_new_tokens) >
        static_cast<std::size_t>(state_->max_length())) {
        throw std::invalid_argument("MiniCPM5 MoE logits trace exceeds its fixed cache capacity");
    }
    const auto params = minicpm5_moe_sampling_params_from_config(cfg, config_.id_eos);
    auto sampler = create_minicpm5_moe_sampler(params);
    sampler->reset();
    reset_generation_context();
    state_->set_prompt_length(static_cast<int32_t>(input_ids.size()));

    LogitsTrace trace;
    std::vector<float> logits;
    for (const int32_t token_id : input_ids) {
        run_step(token_id, logits);
        trace.rows.push_back(logits);
    }
    for (int32_t step = 0; step < max_new_tokens; ++step) {
        const auto result =
            sampler->sample(logits.data(), static_cast<int32_t>(logits.size()), params);
        if (result.is_eos || result.token_id == params.eos_token_id || step + 1 >= max_new_tokens) {
            break;
        }
        if (kv_cache_full(*state_))
            break;
        run_step(result.token_id, logits);
        trace.rows.push_back(logits);
    }
    return trace;
}

} // namespace trtmc
