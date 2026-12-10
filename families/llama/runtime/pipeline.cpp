/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/llama/runtime/pipeline.h"

#include "families/llama/runtime/chat_templates.h"
#include "families/llama/runtime/kv_cache.h"
#include "families/llama/runtime/task_config.h"
#include "families/llama/runtime/tensor_names.h"
#include "trtmc/internal/config.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>

namespace trtmc {

namespace {

// The next decode step would store one more K/V row. A full cache ends the
// generation, as max_new_tokens does, instead of dropping the prompt's rows.
// A state without a length limit (max_length() < 0) never fills.
bool kv_cache_full(const LlamaInferenceState& state) {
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

// Legacy diagnostics can request a prefix trace. Public requests only confirm
// IDs explicitly supplied by the operator for an exact tokenizer comparison.
void trace_prefill_ids(const std::vector<int32_t>& ids, bool legacy) {
    const char* trace = std::getenv("TRTMC_LLAMA_TRACE_PREFILL_IDS");
    if (ids.empty() || !trace || std::strcmp(trace, "1") != 0)
        return;
    const char* expected = std::getenv("TRTMC_LLAMA_EXPECT_PREFILL_IDS");
    if (!legacy && !expected)
        return;
    std::ostringstream encoded;
    for (std::size_t i = 0; i < ids.size(); ++i)
        encoded << (i ? " " : "") << ids[i];
    const auto text = encoded.str();
    if (legacy || text == expected)
        std::cerr << "[trtmc.prefill_ids] " << text << '\n';
}

const float* checked_logits(const Tensor& tensor, int32_t vocab, int32_t rows) {
    if (!tensor.data || reinterpret_cast<std::uintptr_t>(tensor.data) % alignof(float) ||
        tensor.dtype != DType::kFloat32 || vocab <= 0 || rows <= 0 || tensor.shape.empty() ||
        tensor.shape.back() != vocab ||
        (tensor.shape.size() != 1 && !(tensor.shape.size() == 2 && (tensor.shape.front() == rows ||
                                                                    tensor.shape.front() == 1))))
        throw std::runtime_error("Llama engine returned invalid FP32 logits");
    return static_cast<const float*>(tensor.data);
}

LlamaTextGenConfig normalize_eos_token_ids(LlamaTextGenConfig config) {
    if (config.id_eos_ids.empty() && config.id_eos >= 0)
        config.id_eos_ids.push_back(config.id_eos);
    if (!config.id_eos_ids.empty())
        config.id_eos = config.id_eos_ids.front();
    return config;
}

std::string normalize_generation_mode(std::string mode) {
    std::transform(mode.begin(), mode.end(), mode.begin(),
                   [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    std::replace(mode.begin(), mode.end(), '-', '_');
    return mode;
}

} // namespace

LlamaTextGenerationPipeline::LlamaTextGenerationPipeline(std::unique_ptr<ITrtModule> decoder,
                                                         std::unique_ptr<LlamaInferenceState> state,
                                                         LlamaTextGenConfig config,
                                                         std::shared_ptr<ITokenizer> tokenizer,
                                                         std::unique_ptr<ITrtModule> prefill,
                                                         std::shared_ptr<void> distributed_owner)
    : distributed_owner_(std::move(distributed_owner)), decoder_(std::move(decoder)),
      prefill_(std::move(prefill)), state_(std::move(state)),
      config_(normalize_eos_token_ids(std::move(config))), tokenizer_(std::move(tokenizer)),
      logits_output_name_(config_.logits_output_name) {
    if (!decoder_ || !decoder_->ok())
        throw std::runtime_error("LlamaTextGenerationPipeline: invalid decoder module");
    if (config_.single_forward)
        return;
    if (!prefill_ || !prefill_->ok())
        throw std::runtime_error("LlamaTextGenerationPipeline: invalid prefill module");
    if (!tokenizer_)
        throw std::runtime_error("LlamaTextGenerationPipeline: invalid tokenizer");
    if (!state_ || !state_->ok()) {
        throw std::runtime_error("LlamaTextGenerationPipeline: invalid inference state");
    }

    decoder_->enable_cuda_graph();
}

// Encode a prompt, optionally applying a chat template first.
// Deduplicates the leading BOS token that chat templates embed but
// the tokenizer's add_special_tokens may also prepend.
static std::vector<int32_t> encode_prompt(const ITokenizer& tokenizer,
                                          const LlamaTextGenConfig& config,
                                          const std::string& prompt,
                                          const TextGenerationConfig& cfg) {
    std::string effective = prompt;
    bool templated = false;
    if (cfg.use_chat_template && !config.chat_template_format.empty()) {
        effective =
            llama_apply_chat_template(config.chat_template_format, prompt, cfg.enable_thinking);
        templated = true;
    }
    auto ids = tokenizer.encode(effective);
    if (templated && ids.size() >= 2 && config.id_bos >= 0 && ids[0] == config.id_bos &&
        ids[1] == config.id_bos) {
        ids.erase(ids.begin());
    }
    return ids;
}

std::vector<internal::TaskInstance> LlamaTextGenerationPipeline::task_bindings() {
    if (config_.single_forward)
        return {};
    return {internal::bind<internal::ITextContinuation>(*this, llama::task_fields(true))};
}

TextResult LlamaTextGenerationPipeline::run(const internal::TextContinuationRequest& input,
                                            internal::ConfigView supplied) {
    if (config_.single_forward)
        throw std::invalid_argument(
            "Llama single-forward logits do not implement text continuation");
    const auto cfg = llama::task_config(supplied, true);
    if (resolve_generation_mode(cfg) != "ar" || cfg.eos_token_id >= config_.vocab_size)
        throw internal::ConfigError("unsupported Llama autoregressive configuration");
    const auto capacity = state_->max_length();
    if (auto* text = std::get_if<std::string_view>(&input.prefix)) {
        if (!text->empty() && !text->data())
            throw std::invalid_argument("Llama text prefix storage is missing");
        const auto content =
            llama_user_content(*text, config_.chat_template_format, cfg.use_chat_template);
        tokenizer_->validate_input_size(content.size(), capacity < 0 ? INT32_MAX : capacity);
        return continue_ids(encode_prompt(*tokenizer_, config_, std::string(content), cfg), cfg);
    }
    return continue_ids(
        llama::token_prefix(std::get<Span<const int32_t>>(input.prefix),
                            static_cast<std::size_t>(capacity < 0 ? INT32_MAX : capacity),
                            config_.vocab_size, cfg.use_chat_template),
        cfg);
}

TextResult LlamaTextGenerationPipeline::generate(const std::string& prompt,
                                                 const TextGenerationConfig& cfg) {

    if (config_.single_forward)
        throw std::invalid_argument("single forward pass requires token IDs");
    return continue_ids(encode_prompt(*tokenizer_, config_, prompt, cfg), cfg, true);
}

TextResult LlamaTextGenerationPipeline::continue_ids(const std::vector<int32_t>& input_ids,
                                                     const TextGenerationConfig& cfg,
                                                     bool legacy_trace) {
    const std::lock_guard<std::mutex> lock(generation_mutex_);
    if (std::any_of(input_ids.begin(), input_ids.end(),
                    [&](int32_t id) { return id < 0 || id >= config_.vocab_size; }))
        throw std::invalid_argument("Llama prefix contains an out-of-vocabulary token");

    int32_t max_new = (cfg.max_new_tokens > 0) ? cfg.max_new_tokens : 128;
    auto sp = llama_sampling_params_from_config(cfg, config_.id_eos_ids);
    last_setup_ms_ = 0.0;
    auto timed = generate_from_ids(input_ids, max_new, sp, cfg);
    trace_prefill_ids(input_ids, legacy_trace);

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

LlamaTextGenerationPipeline::GenerationResult
LlamaTextGenerationPipeline::generate_ids(const std::vector<int32_t>& input_ids,
                                          const TextGenerationConfig& cfg) {
    if (config_.single_forward) {
        const auto length = static_cast<int64_t>(input_ids.size());
        if (length < 1 || length > config_.prefill_max_length)
            throw std::invalid_argument("single forward pass input exceeds the engine profile");
        for (auto id : input_ids)
            if (id < 0 || id >= config_.vocab_size)
                throw std::invalid_argument("single forward pass token ID outside vocabulary");
        std::vector<int32_t> positions(input_ids.size());
        std::iota(positions.begin(), positions.end(), 0);
        // The single forward pass uses is_causal=False, all-valid tokens, positions 0..L-1.
        std::vector<float> mask(input_ids.size() * input_ids.size(), 0.0F);
        const auto outputs = decoder_->forward({
            {"token_id", {const_cast<int32_t*>(input_ids.data()), {length}, DType::kInt32}},
            {"position_id", {positions.data(), {length}, DType::kInt32}},
            {"attention_mask", {mask.data(), {length, length}, DType::kFloat32}},
        });
        const auto& logits = outputs.at(logits_output_name_);
        if (logits.dtype != DType::kFloat32 ||
            logits.shape != std::vector<int64_t>{length, config_.vocab_size})
            throw std::runtime_error("single forward pass engine must return all sequence logits");
        const auto* values =
            checked_logits(logits, config_.vocab_size, static_cast<int32_t>(length));
        return GenerationResult{input_ids, {values, values + logits.numel()}};
    }
    int32_t max_new = cfg.max_new_tokens; // honour exact value (0 = no generation)
    auto sp = llama_sampling_params_from_config(cfg, config_.id_eos_ids);
    auto generated = generate_from_ids(input_ids, max_new, sp, cfg);
    if (max_new > 0)
        trace_prefill_ids(input_ids, true);
    return GenerationResult{std::move(generated.token_ids), {}};
}

namespace {

void require_prefill_kv_pointers(ITrtModule& prefill, const LlamaTextGenConfig& cfg,
                                 std::vector<const void*>& pk, std::vector<const void*>& pv) {
    pk.resize(static_cast<std::size_t>(cfg.num_layers));
    pv.resize(static_cast<std::size_t>(cfg.num_layers));
    for (int32_t layer = 0; layer < cfg.num_layers; ++layer) {
        const auto index = static_cast<std::size_t>(layer);
        pk[index] = prefill.device_ptr(llama_expand_layer_name(cfg.present_k_pattern, layer));
        pv[index] = prefill.device_ptr(llama_expand_layer_name(cfg.present_v_pattern, layer));
        if (pk[index] == nullptr || pv[index] == nullptr) {
            throw std::runtime_error(
                "LlamaTextGenerationPipeline: prefill module is missing K/V output for layer " +
                std::to_string(layer));
        }
    }
}

void require_batched_prefill_contract(ITrtModule& prefill, const LlamaTextGenConfig& cfg,
                                      int32_t sq, LlamaInferenceState* state) {
    if (!prefill.ok())
        throw std::runtime_error("LlamaTextGenerationPipeline: invalid prefill module");
    if (sq <= 0)
        throw std::runtime_error(
            "LlamaTextGenerationPipeline: prefill requires a non-empty prompt");
    if (cfg.prefill_max_length <= 0 || cfg.num_layers <= 0 || cfg.vocab_size <= 0)
        throw std::runtime_error("LlamaTextGenerationPipeline: invalid prefill configuration");
    auto* kv = dynamic_cast<LlamaKvCache*>(state);
    if (kv == nullptr)
        throw std::runtime_error("LlamaTextGenerationPipeline: prefill requires LlamaKvCache");
}

int32_t resolve_prefill_chunk_limit(const LlamaTextGenConfig& cfg) {
    if (cfg.prefill_max_length <= 0)
        throw std::runtime_error("Llama prefill engine has no valid profile capacity");
    return cfg.prefill_max_length;
}

void validate_generation_capacity(const std::vector<int32_t>& input_ids, int32_t max_new_tokens,
                                  LlamaInferenceState* state) {
    const auto* kv = dynamic_cast<const LlamaKvCache*>(state);
    if (kv == nullptr)
        throw std::runtime_error("Llama generation requires LlamaKvCache");

    const auto capacity = static_cast<std::size_t>(kv->max_length());
    if (input_ids.size() > capacity ||
        (max_new_tokens > 0 &&
         static_cast<std::size_t>(max_new_tokens) > capacity - input_ids.size())) {
        // A request error, not a runtime fault: the server answers ConfigError as
        // an invalid request and keeps the worker. Keep the wording: AIPerf
        // qualification matches "exceed ... KV cache" to find the capacity.
        throw internal::ConfigError(
            "Llama requested prompt and generation exceed the model's fixed KV cache capacity (" +
            std::to_string(input_ids.size()) + " prompt + " + std::to_string(max_new_tokens) +
            " new tokens > " + std::to_string(capacity) + " rows)");
    }
}
} // namespace

void LlamaTextGenerationPipeline::run_prefill_batched(const std::vector<int32_t>& input_ids,
                                                      std::vector<float>& logits) {
    const auto sq = static_cast<int32_t>(input_ids.size());
    require_batched_prefill_contract(*prefill_, config_, sq, state_.get());
    auto* kv = static_cast<LlamaKvCache*>(state_.get());

    // The prefill module shares the same external KV cache buffers as the
    // decode module(s), so we rebind the cache_k/cache_v inputs onto the
    // prefill execution context before running.
    kv->bind_cache_inputs(*prefill_);
    if (sq > kv->max_length()) {
        throw std::runtime_error("Llama sequence exceeds the model's fixed KV cache capacity");
    }

    std::vector<const void*> pk, pv;
    require_prefill_kv_pointers(*prefill_, config_, pk, pv);

    const int32_t chunk_limit = resolve_prefill_chunk_limit(config_);
    int32_t launches = 0;
    int32_t max_chunk = 0;
    for (int32_t start = 0; start < sq;) {
        const int32_t chunk_size = std::min(chunk_limit, sq - start);
        run_prefill_chunk(input_ids.data() + start, chunk_size, pk, pv, *kv, logits);
        ++launches;
        max_chunk = std::max(max_chunk, chunk_size);
        start += chunk_size;
    }
    std::cerr << "[trtmc.prefill] tokens=" << sq << " launches=" << launches
              << " max_chunk=" << max_chunk << '\n';
}

void LlamaTextGenerationPipeline::run_prefill_chunk(const int32_t* token_ids, int32_t chunk_size,
                                                    const std::vector<const void*>& present_k,
                                                    const std::vector<const void*>& present_v,
                                                    LlamaKvCache& kv, std::vector<float>& logits) {
    TensorMap inputs;
    Tensor token_tensor;
    token_tensor.data = const_cast<int32_t*>(token_ids);
    token_tensor.shape = {static_cast<int64_t>(chunk_size)};
    token_tensor.dtype = DType::kInt32;
    inputs[config_.token_id_name] = token_tensor;
    state_->prepare_step(inputs, chunk_size);

    TensorMap outputs = prefill_->forward(inputs);
    const auto logits_it = outputs.find(config_.logits_output_name);
    if (logits_it == outputs.end()) {
        throw std::runtime_error(
            "LlamaTextGenerationPipeline: prefill module has no logits output");
    }

    const auto& logits_tensor = logits_it->second;
    const auto* values = checked_logits(logits_tensor, config_.vocab_size, chunk_size);
    const auto width = static_cast<std::size_t>(config_.vocab_size);
    const auto rows = logits_tensor.shape.size() == 2 ? logits_tensor.shape.front() : 1;
    const auto* last = values + static_cast<std::size_t>(rows - 1) * width;
    logits.assign(last, last + width);
    kv.append_prefill_kv(present_k, present_v, chunk_size);
}

void LlamaTextGenerationPipeline::run_prefill(const std::vector<int32_t>& input_ids,
                                              std::vector<float>& logits) {
    // The prefill logits give the first new token. The decoder's CUDA graph is
    // captured by its first real step, so no priming launch is needed here.
    run_prefill_batched(input_ids, logits);
    state_->mark_prefill_complete();
}

std::string
LlamaTextGenerationPipeline::resolve_generation_mode(const TextGenerationConfig& cfg) const {
    std::string mode = normalize_generation_mode(cfg.text_generation_mode);
    if (mode.empty() || mode == "auto" || mode == "autoregressive")
        return "ar";
    return mode;
}

void LlamaTextGenerationPipeline::reset_generation_context() {
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    state_->reset();
    state_bound_ = false;
    decoder_->reset_execution_context();
    prefill_->reset_execution_context();
    last_setup_ms_ = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

LlamaTextGenerationPipeline::TimedGenResult LlamaTextGenerationPipeline::generate_from_ids(
    const std::vector<int32_t>& input_ids, int32_t max_new_tokens,
    const LlamaSamplingParams& params, const TextGenerationConfig& cfg) {
    using Clock = std::chrono::steady_clock;
    if (max_new_tokens == 0 || input_ids.empty())
        return TimedGenResult{input_ids, 0.0, 0.0};
    validate_generation_capacity(input_ids, max_new_tokens, state_.get());

    const std::string mode = resolve_generation_mode(cfg);
    if (mode != "ar")
        throw std::runtime_error("LlamaTextGenerationPipeline: unsupported generation mode '" +
                                 mode + "'");
    auto active_sampler = create_llama_sampler(params);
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

bool LlamaTextGenerationPipeline::should_stop_on_answer(const std::vector<int32_t>& output,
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

int32_t LlamaTextGenerationPipeline::run_decode_loop(
    LlamaISampler* sampler, const LlamaSamplingParams& params, std::vector<int32_t>& output,
    std::vector<float>& logits, int32_t max_new_tokens, const TextGenerationConfig& cfg,
    int32_t prompt_token_count) {
    const int32_t vocab_size = static_cast<int32_t>(logits.size());
    const int32_t stop_interval = std::max(cfg.stop_check_interval, 1);
    int32_t steps = 0;
    for (int32_t step = 0; step < max_new_tokens; ++step) {
        const LlamaSampleResult result = sampler->sample(logits.data(), vocab_size, params);
        const bool is_eos = result.is_eos || llama_is_eos_token(params, result.token_id);
        output.push_back(result.token_id);
        ++steps;
        if (should_stop_on_answer(output, prompt_token_count, cfg, steps, stop_interval, is_eos))
            break;
        if (is_eos)
            break;
        // The sampled token is the last one requested: its logits would never
        // be read, so do not spend a decoder step on them.
        if (step + 1 >= max_new_tokens)
            break;
        if (kv_cache_full(*state_))
            break;
        run_step(result.token_id, logits);
    }
    return steps;
}

ITrtModule& LlamaTextGenerationPipeline::bind_decoder_for_step() {
    if (!state_bound_) {
        state_->bind_to(*decoder_);
        state_bound_ = true;
    }
    return *decoder_;
}

void LlamaTextGenerationPipeline::run_step(int32_t token_id, std::vector<float>& logits) {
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
        throw std::runtime_error("LlamaTextGenerationPipeline: no '" + logits_output_name_ +
                                 "' output");
    }

    const auto& logits_tensor = it->second;
    const auto* values = checked_logits(logits_tensor, config_.vocab_size, 1);
    logits.assign(values, values + config_.vocab_size);

    state_->advance();
}

} // namespace trtmc
