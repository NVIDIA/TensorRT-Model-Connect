/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/mixtral/runtime/pipeline.h"

#include "families/mixtral/runtime/chat_templates.h"
#include "families/mixtral/runtime/kv_cache.h"
#include "families/mixtral/runtime/tensor_names.h"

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
bool kv_cache_full(const MixtralInferenceState& state) {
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

MixtralTextGenerationPipeline::MixtralTextGenerationPipeline(
    std::unique_ptr<ITrtModule> decoder, std::unique_ptr<MixtralInferenceState> state,
    MixtralTextGenConfig config, std::shared_ptr<ITokenizer> tokenizer,
    std::unique_ptr<ITrtModule> prefill, std::shared_ptr<void> distributed_owner)
    : distributed_owner_(std::move(distributed_owner)), decoder_(std::move(decoder)),
      prefill_(std::move(prefill)), state_(std::move(state)), config_(std::move(config)),
      tokenizer_(std::move(tokenizer)), logits_output_name_(config_.logits_output_name) {
    if (!decoder_ || !decoder_->ok())
        throw std::runtime_error("MixtralTextGenerationPipeline: invalid decoder module");
    if (prefill_ && !prefill_->ok())
        throw std::runtime_error("MixtralTextGenerationPipeline: invalid prefill module");
    if (!tokenizer_)
        throw std::runtime_error("MixtralTextGenerationPipeline: invalid tokenizer");
    if (!state_ || !state_->ok()) {
        throw std::runtime_error("MixtralTextGenerationPipeline: invalid inference state");
    }

    decoder_->enable_cuda_graph();
}

// Encode a prompt, optionally applying a chat template first.
// Deduplicates the leading BOS token that chat templates embed but
// the tokenizer's add_special_tokens may also prepend.
static std::vector<int32_t> encode_prompt(const ITokenizer& tokenizer,
                                          const MixtralTextGenConfig& config,
                                          const std::string& prompt,
                                          const TextGenerationConfig& cfg) {
    std::string effective = prompt;
    bool templated = false;
    if (cfg.use_chat_template && !config.chat_template_format.empty()) {
        effective =
            mixtral_apply_chat_template(config.chat_template_format, prompt, cfg.enable_thinking);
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
using internal::ConfigKind;
const internal::ConfigField fields[] = {
    {"generation_mode", ConfigKind::String, std::string_view{"auto"},
     "Use auto or autoregressive continuation."},
    {"stop_on_boxed_answer", ConfigKind::Bool, false,
     "Stop on a complete boxed answer or nonempty final answer."},
    {"stop_check_interval", ConfigKind::I64, std::int64_t{16},
     "Check the answer after this many tokens. Nonpositive values select one."},
    {"max_new_tokens", ConfigKind::I64, std::int64_t{128},
     "Token budget. Nonpositive values select 128."},
    {"eos_token_id", ConfigKind::I64, std::int64_t{-1},
     "Override the checkpoint EOS. Any negative value selects the checkpoint default."},
    {"temperature", ConfigKind::F64, 1.0, "Nonnegative sampling temperature."},
    {"top_k", ConfigKind::I64, std::int64_t{1},
     "Top-k sampling cutoff. Nonpositive values leave the vocabulary unrestricted."},
    {"top_p", ConfigKind::F64, 1.0, "Nucleus probability cutoff. Zero selects greedy decoding."},
    {"min_p", ConfigKind::F64, 0.0, "Minimum relative token probability."},
    {"seed", ConfigKind::I64, std::int64_t{-1},
     "Sampling seed. A negative seed selects the native default."},
    {"repetition_penalty", ConfigKind::F64, 1.0,
     "Positive compatibility setting. The native sampler retains its original token scores."},
    {"use_chat_template", ConfigKind::Bool, false,
     "Render a single user message with a recognized bundle template."},
    {"enable_thinking", ConfigKind::Bool, true, "Include the thinking prefix when rendering chat."},
};

std::int32_t integer_option(internal::ConfigView cfg, std::string_view name) {
    const auto value = *internal::config_get<std::int64_t>(cfg, fields, name);
    if (value < INT32_MIN || value > INT32_MAX)
        throw internal::ConfigError(std::string(name) + " must fit a signed 32-bit integer");
    return static_cast<std::int32_t>(value);
}

float numeric_option(internal::ConfigView cfg, std::string_view name, double maximum) {
    const auto value = *internal::config_get<double>(cfg, fields, name);
    if (!std::isfinite(value) || value < 0.0 || value > maximum)
        throw internal::ConfigError(std::string(name) + " is outside the supported range");
    const auto result = static_cast<float>(value);
    if (value > 0.0 && result == 0.0F)
        throw internal::ConfigError(std::string(name) + " is too small for the native sampler");
    return result;
}
} // namespace
std::vector<internal::TaskInstance> MixtralTextGenerationPipeline::task_bindings() {
    return {internal::bind<internal::ITextContinuation>(*this, fields)};
}
TextResult MixtralTextGenerationPipeline::run(const internal::TextContinuationRequest& request,
                                              internal::ConfigView opts) {
    internal::validate_config(fields, opts);
    TextGenerationConfig cfg;
    cfg.max_new_tokens = integer_option(opts, "max_new_tokens");
    cfg.eos_token_id = integer_option(opts, "eos_token_id");
    cfg.top_k = integer_option(opts, "top_k");
    cfg.seed = integer_option(opts, "seed");
    cfg.stop_check_interval = integer_option(opts, "stop_check_interval");
    cfg.stop_on_boxed_answer = *internal::config_get<bool>(opts, fields, "stop_on_boxed_answer");
    cfg.temperature = numeric_option(opts, "temperature", std::numeric_limits<float>::max());
    cfg.top_p = numeric_option(opts, "top_p", 1.0);
    cfg.min_p = numeric_option(opts, "min_p", 1.0);
    const auto mode = *internal::config_get<std::string_view>(opts, fields, "generation_mode");
    if (mode.size() > std::string_view{"autoregressive"}.size())
        throw internal::ConfigError("unsupported Mixtral generation mode");
    cfg.text_generation_mode = mode;
    cfg.use_chat_template = *internal::config_get<bool>(opts, fields, "use_chat_template");
    cfg.enable_thinking = *internal::config_get<bool>(opts, fields, "enable_thinking");
    const auto penalty = *internal::config_get<double>(opts, fields, "repetition_penalty");
    if (resolve_generation_mode(cfg) != "ar" || cfg.eos_token_id >= config_.vocab_size ||
        !std::isfinite(penalty) || penalty <= 0 || penalty > std::numeric_limits<float>::max())
        throw internal::ConfigError("unsupported Mixtral continuation controls");
    const auto capacity = state_->max_length();
    const auto limit = static_cast<std::size_t>(capacity >= 0 ? capacity : INT32_MAX);
    std::vector<std::int32_t> input_ids;
    if (const auto* text = std::get_if<std::string_view>(&request.prefix)) {
        if (text->size() > kMaxRawPrefixBytes)
            throw std::invalid_argument("Mixtral raw prefix exceeds 256 KiB");
        if (!text->empty() && !text->data())
            throw std::invalid_argument("Mixtral text prefix storage is missing");
        input_ids = encode_prompt(*tokenizer_, config_, std::string(*text), cfg);
    } else {
        if (cfg.use_chat_template)
            throw internal::ConfigError(
                "Mixtral token prefixes must contain any desired chat formatting");
        const auto ids = std::get<Span<const std::int32_t>>(request.prefix);
        if (ids.size() > limit)
            throw internal::ConfigError("Mixtral token prefix exceeds cache capacity");
        if (!ids.empty()) {
            if (!ids.data() || reinterpret_cast<std::uintptr_t>(ids.data()) % alignof(std::int32_t))
                throw std::invalid_argument("Mixtral requires aligned token prefix storage");
            input_ids.assign(ids.begin(), ids.end());
        }
    }
    if (input_ids.size() > limit)
        throw internal::ConfigError("Mixtral tokenized prompt exceeds cache capacity");
    if (std::any_of(input_ids.begin(), input_ids.end(),
                    [&](auto id) { return id < 0 || id >= config_.vocab_size; }))
        throw std::invalid_argument("Mixtral token ID outside checkpoint vocabulary");
    int32_t max_new = (cfg.max_new_tokens > 0) ? cfg.max_new_tokens : 128;
    int32_t eos = (cfg.eos_token_id >= 0) ? cfg.eos_token_id : config_.id_eos;

    auto sp = mixtral_sampling_params_from_config(cfg, eos);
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

MixtralTextGenerationPipeline::GenerationResult
MixtralTextGenerationPipeline::generate_ids(const std::vector<int32_t>& input_ids,
                                            const TextGenerationConfig& cfg) {
    int32_t max_new = cfg.max_new_tokens; // honour exact value (0 = no generation)
    int32_t eos = (cfg.eos_token_id >= 0) ? cfg.eos_token_id : config_.id_eos;
    auto sp = mixtral_sampling_params_from_config(cfg, eos);
    return GenerationResult{generate_from_ids(input_ids, max_new, sp, cfg).token_ids};
}

namespace {

void copy_logits(const Tensor& out, int32_t vocabulary, bool allow_multiple_rows,
                 std::vector<float>& destination) {
    if (!out.data || out.dtype != DType::kFloat32 || out.shape.empty() || vocabulary <= 0 ||
        out.shape.back() != vocabulary ||
        reinterpret_cast<std::uintptr_t>(out.data) % alignof(float))
        throw std::runtime_error("Mixtral engine returned invalid FP32 logits");
    std::size_t count = 1;
    for (auto extent : out.shape) {
        if (extent <= 0 || static_cast<std::uint64_t>(extent) >
                               std::numeric_limits<std::size_t>::max() / sizeof(float) / count)
            throw std::runtime_error("invalid Mixtral logits extent");
        count *= static_cast<std::size_t>(extent);
    }
    if (!allow_multiple_rows && count != static_cast<std::size_t>(vocabulary))
        throw std::runtime_error("Mixtral decoder requires one vocabulary row");
    const auto* end = static_cast<const float*>(out.data) + count;
    destination.assign(end - vocabulary, end);
}

void require_prefill_kv_pointers(ITrtModule& prefill, const MixtralTextGenConfig& cfg,
                                 const MixtralKvCache& cache, int32_t rows,
                                 std::vector<const void*>& pk, std::vector<const void*>& pv) {
    pk.resize(static_cast<std::size_t>(cfg.num_layers));
    pv.resize(static_cast<std::size_t>(cfg.num_layers));
    for (int32_t layer = 0; layer < cfg.num_layers; ++layer) {
        const auto index = static_cast<std::size_t>(layer);
        pk[index] = cache.prefill_output(
            prefill, mixtral_expand_layer_name(cfg.present_k_pattern, layer), rows);
        pv[index] = cache.prefill_output(
            prefill, mixtral_expand_layer_name(cfg.present_v_pattern, layer), rows);
    }
}

void require_batched_prefill_contract(ITrtModule& prefill, const MixtralTextGenConfig& cfg,
                                      int32_t sq, MixtralInferenceState* state) {
    if (!prefill.ok())
        throw std::runtime_error("MixtralTextGenerationPipeline: invalid prefill module");
    if (sq <= 0)
        throw std::runtime_error(
            "MixtralTextGenerationPipeline: prefill requires a non-empty prompt");
    if (cfg.prefill_max_length <= 0 || cfg.num_layers <= 0 || cfg.vocab_size <= 0)
        throw std::runtime_error("MixtralTextGenerationPipeline: invalid prefill configuration");
    if (sq > cfg.prefill_max_length)
        throw std::runtime_error(
            "MixtralTextGenerationPipeline: prompt exceeds the prefill profile");
    auto* kv = dynamic_cast<MixtralKvCache*>(state);
    if (kv == nullptr)
        throw std::runtime_error("MixtralTextGenerationPipeline: prefill requires MixtralKvCache");
}

} // namespace

void MixtralTextGenerationPipeline::run_prefill_batched(const std::vector<int32_t>& input_ids,
                                                        std::vector<float>& logits) {
    const auto sq = static_cast<int32_t>(input_ids.size());
    require_batched_prefill_contract(*prefill_, config_, sq, state_.get());
    auto* kv = static_cast<MixtralKvCache*>(state_.get());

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
            "MixtralTextGenerationPipeline: prefill module has no logits output");

    copy_logits(logits_it->second, config_.vocab_size, true, logits);

    std::vector<const void*> pk, pv;
    require_prefill_kv_pointers(*prefill_, config_, *kv, sq, pk, pv);
    kv->write_prefill_kv(pk, pv, sq);
}

void MixtralTextGenerationPipeline::prime_decoder_after_batched_prefill(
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

void MixtralTextGenerationPipeline::run_prefill(const std::vector<int32_t>& input_ids,
                                                std::vector<float>& logits) {
    // A prompt longer than the prefill profile keeps the token loop. One longer
    // than the KV cache was already rejected by set_prompt_length().
    if (prefill_ && static_cast<int32_t>(input_ids.size()) <= config_.prefill_max_length) {
        run_prefill_batched(input_ids, logits);
        prime_decoder_after_batched_prefill(input_ids);
    } else {
        for (const int32_t token : input_ids)
            run_step(token, logits);
    }
    state_->mark_prefill_complete();
}

std::string
MixtralTextGenerationPipeline::resolve_generation_mode(const TextGenerationConfig& cfg) const {
    std::string mode = normalize_generation_mode(cfg.text_generation_mode);
    if (mode.empty() || mode == "auto" || mode == "autoregressive")
        return "ar";
    return mode;
}

void MixtralTextGenerationPipeline::reset_generation_context() {
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    state_->reset();
    state_bound_ = false;
    decoder_->reset_execution_context();
    if (prefill_)
        prefill_->reset_execution_context();
    last_setup_ms_ = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

MixtralTextGenerationPipeline::TimedGenResult MixtralTextGenerationPipeline::generate_from_ids(
    const std::vector<int32_t>& input_ids, int32_t max_new_tokens,
    const MixtralSamplingParams& params, const TextGenerationConfig& cfg) {
    using Clock = std::chrono::steady_clock;
    if (max_new_tokens == 0 || input_ids.empty())
        return TimedGenResult{input_ids, 0.0, 0.0};

    const std::string mode = resolve_generation_mode(cfg);
    if (mode != "ar")
        throw std::runtime_error("MixtralTextGenerationPipeline: unsupported generation mode '" +
                                 mode + "'");
    auto active_sampler = create_mixtral_sampler(params);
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

bool MixtralTextGenerationPipeline::should_stop_on_answer(const std::vector<int32_t>& output,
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

int32_t MixtralTextGenerationPipeline::run_decode_loop(
    MixtralISampler* sampler, const MixtralSamplingParams& params, std::vector<int32_t>& output,
    std::vector<float>& logits, int32_t max_new_tokens, const TextGenerationConfig& cfg,
    int32_t prompt_token_count) {
    const int32_t vocab_size = static_cast<int32_t>(logits.size());
    const int32_t stop_interval = std::max(cfg.stop_check_interval, 1);
    int32_t steps = 0;
    for (int32_t step = 0; step < max_new_tokens; ++step) {
        const MixtralSampleResult result = sampler->sample(logits.data(), vocab_size, params);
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

ITrtModule& MixtralTextGenerationPipeline::bind_decoder_for_step() {
    if (!state_bound_) {
        state_->bind_to(*decoder_);
        state_bound_ = true;
    }
    return *decoder_;
}

void MixtralTextGenerationPipeline::run_step(int32_t token_id, std::vector<float>& logits) {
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
        throw std::runtime_error("MixtralTextGenerationPipeline: no '" + logits_output_name_ +
                                 "' output");
    }

    copy_logits(it->second, config_.vocab_size, false, logits);

    state_->advance();
}

} // namespace trtmc
