/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/mamba/runtime/pipeline.h"

#include "families/mamba/runtime/chat_templates.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cuda_runtime.h>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
using SteadyClock = std::chrono::steady_clock;
using TimePoint = SteadyClock::time_point;
inline double elapsed_ms(TimePoint start, TimePoint end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}
} // namespace

namespace trtmc {

RecurrentPipeline::RecurrentPipeline(std::unique_ptr<ITrtModule> decoder,
                                     std::unique_ptr<MambaInferenceState> state,
                                     RecurrentGenConfig config, cudaStream_t stream,
                                     const char* name, std::shared_ptr<ITokenizer> tokenizer,
                                     std::string model_id_str, std::unique_ptr<ITrtModule> prefill)
    : decoder_(std::move(decoder)), state_(std::move(state)), prefill_(std::move(prefill)),
      config_(config), stream_(stream), name_(name), tokenizer_(std::move(tokenizer)),
      model_id_(std::move(model_id_str)) {
    if (!decoder_ || !decoder_->ok() || !state_ || !state_->ok() || config_.vocab_size <= 0)
        throw std::runtime_error(std::string(name_) + ": invalid decoder, state, or vocabulary");
    if (prefill_) {
        if (!prefill_->ok())
            throw std::runtime_error(std::string(name_) + ": invalid prefill module");
        const auto rows = prefill_->input_profile_shape("token_id", prefill_->profile_idx(),
                                                        ProfileShapeSelector::kMax);
        if (rows.size() != 1 || rows[0] < 1 || rows[0] > INT32_MAX)
            throw std::runtime_error(std::string(name_) + ": invalid prefill token profile");
        prefill_rows_ = static_cast<int32_t>(rows[0]);
    }
}

static std::vector<int32_t> encode_prompt(const ITokenizer& tokenizer,
                                          const RecurrentGenConfig& config,
                                          const std::string& prompt,
                                          const TextGenerationConfig& cfg) {
    std::string effective = prompt;
    bool templated = false;
    if (cfg.use_chat_template && !config.chat_template_format.empty()) {
        effective =
            mamba_apply_chat_template(config.chat_template_format, prompt, cfg.enable_thinking);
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
     "Only the neutral repetition penalty is supported."},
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
const void* logits_output(ITrtModule& engine, std::int32_t vocabulary) {
    const auto shape = engine.tensor_shape("logits");
    if (!engine.has_output("logits") || engine.tensor_dtype("logits") != DType::kFloat32 ||
        shape.empty() || shape.back() != vocabulary ||
        !std::all_of(shape.begin(), shape.end() - 1, [](auto dimension) { return dimension == 1; }))
        throw std::runtime_error("Mamba engine must return one FP32 logit per vocabulary token");
    const auto* pointer = engine.device_ptr("logits");
    if (!pointer)
        throw std::runtime_error("Mamba engine has no logits storage");
    return pointer;
}

void copy_logits(std::vector<float>& logits, const void* device, int32_t vocabulary) {
    logits.resize(static_cast<std::size_t>(vocabulary));
    const auto status =
        cudaMemcpy(logits.data(), device, logits.size() * sizeof(float), cudaMemcpyDeviceToHost);
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("Mamba logits transfer failed: ") +
                                 cudaGetErrorString(status));
}
} // namespace

std::vector<internal::TaskInstance> RecurrentPipeline::task_bindings() {
    return {internal::bind<internal::ITextContinuation>(*this, fields)};
}

TextResult RecurrentPipeline::run(const internal::TextContinuationRequest& request,
                                  internal::ConfigView options) {
    if (!tokenizer_ || !decoder_->ok())
        throw std::runtime_error(std::string(name_) + ": decoder or tokenizer is unavailable");
    internal::validate_config(fields, options);
    const auto mode = *internal::config_get<std::string_view>(options, fields, "generation_mode");
    if (mode != "auto" && mode != "autoregressive" && mode != "raw")
        throw internal::ConfigError("unsupported Mamba generation mode");
    TextGenerationConfig cfg;
    const auto requested = integer_option(options, "max_new_tokens");
    const auto budget = requested > 0 ? requested : 128;
    cfg.top_k = integer_option(options, "top_k");
    cfg.seed = integer_option(options, "seed");
    cfg.eos_token_id = integer_option(options, "eos_token_id");
    if (cfg.eos_token_id >= config_.vocab_size ||
        *internal::config_get<double>(options, fields, "repetition_penalty") != 1.0)
        throw internal::ConfigError("unsupported Mamba sampling configuration");
    cfg.temperature = numeric_option(options, "temperature", std::numeric_limits<float>::max());
    cfg.top_p = numeric_option(options, "top_p", 1.0);
    cfg.min_p = numeric_option(options, "min_p", 1.0);
    cfg.use_chat_template = *internal::config_get<bool>(options, fields, "use_chat_template");
    cfg.enable_thinking = *internal::config_get<bool>(options, fields, "enable_thinking");

    // Recurrent state has no fixed history cache. Its position and engine row counts are int32.
    const auto prefix_limit = static_cast<std::size_t>(INT32_MAX - budget);
    std::vector<std::int32_t> ids;
    if (const auto* text = std::get_if<std::string_view>(&request.prefix)) {
        if (!text->empty() && !text->data())
            throw std::invalid_argument("Mamba text storage is missing");
        if (cfg.use_chat_template && config_.chat_template_format.empty())
            throw internal::ConfigError("Mamba bundle has no supported chat template");
        ids = encode_prompt(*tokenizer_, config_, std::string(*text), cfg);
    } else {
        if (cfg.use_chat_template)
            throw internal::ConfigError("Mamba requires text input to apply chat templating");
        const auto span = std::get<Span<const std::int32_t>>(request.prefix);
        if (span.size() > prefix_limit ||
            (!span.empty() && (!span.data() || reinterpret_cast<std::uintptr_t>(span.data()) %
                                                   alignof(std::int32_t))))
            throw std::invalid_argument("Mamba token prefix has invalid storage or length");
        if (!span.empty())
            ids.assign(span.begin(), span.end());
    }
    if (ids.size() > prefix_limit)
        throw std::invalid_argument("Mamba prefix and output exceed the recurrent position range");
    if (std::any_of(ids.begin(), ids.end(),
                    [&](auto id) { return id < 0 || id >= config_.vocab_size; }))
        throw std::invalid_argument("Mamba token ID is outside the checkpoint vocabulary");
    const auto params = mamba_sampling_params_from_config(cfg, config_.id_eos);
    const auto output = generate_from_ids(ids, budget, params);
    std::vector<std::int32_t> generated(output.begin() + static_cast<std::ptrdiff_t>(ids.size()),
                                        output.end());
    return {tokenizer_->decode(generated), std::move(generated)};
}

RecurrentPipeline::GenerationResult
RecurrentPipeline::generate_ids(const std::vector<int32_t>& input_ids,
                                const TextGenerationConfig& cfg) {
    int32_t max_new = cfg.max_new_tokens;
    int32_t eos = (cfg.eos_token_id >= 0) ? cfg.eos_token_id : config_.id_eos;
    auto sp = mamba_sampling_params_from_config(cfg, eos);
    return GenerationResult{generate_from_ids(input_ids, max_new, sp)};
}

std::vector<int32_t> RecurrentPipeline::generate_from_ids(const std::vector<int32_t>& input_ids,
                                                          int32_t max_new_tokens,
                                                          const MambaSamplingParams& params) {
    if (max_new_tokens == 0 || input_ids.empty())
        return input_ids;

    auto local_sampler = create_mamba_sampler(params);
    auto* active_sampler = local_sampler.get();
    active_sampler->reset();

    state_->reset();
    state_->bind_to(*decoder_);

    prof_prepare_ms_ = prof_forward_ms_ = prof_logits_copy_ms_ = prof_advance_ms_ = 0;
    prof_steps_ = 0;

    std::vector<float> logits;

    // ── Prefill phase ──
    auto t_prefill_start = SteadyClock::now();
    if (prefill_) {
        run_prefill_chunks(input_ids, logits);
    } else {
        for (const auto token : input_ids)
            run_step(token, logits);
    }
    auto t_prefill_end = SteadyClock::now();

    // ── Decode phase ──
    std::vector<int32_t> output = input_ids;
    const int32_t vocab_size = static_cast<int32_t>(logits.size());
    int32_t decode_steps = 0;

    auto t_decode_start = SteadyClock::now();
    for (int32_t step = 0; step < max_new_tokens; ++step) {
        MambaSampleResult result = active_sampler->sample(logits.data(), vocab_size, params);
        output.push_back(result.token_id);
        if (result.is_eos)
            break;
        run_step(result.token_id, logits);
        ++decode_steps;
    }
    auto t_decode_end = SteadyClock::now();

    report_timing(t_prefill_start, t_prefill_end, t_decode_start, t_decode_end,
                  static_cast<int>(input_ids.size()), decode_steps);

    return output;
}

void RecurrentPipeline::report_timing(SteadyClock::time_point t_prefill_start,
                                      SteadyClock::time_point t_prefill_end,
                                      SteadyClock::time_point t_decode_start,
                                      SteadyClock::time_point t_decode_end, int prefill_tokens,
                                      int decode_steps) {
    double prefill_ms = elapsed_ms(t_prefill_start, t_prefill_end);
    double decode_ms = elapsed_ms(t_decode_start, t_decode_end);
    double total_ms = elapsed_ms(t_prefill_start, t_decode_end);

    std::cerr << std::fixed << std::setprecision(1);
    std::cerr << "[trtmc-perf] Prefill: " << prefill_tokens << " tokens, " << prefill_ms << " ms";
    if (prefill_tokens > 0)
        std::cerr << " (" << std::setprecision(1) << (prefill_tokens / (prefill_ms / 1000.0))
                  << " tok/s)";
    std::cerr << "\n";

    std::cerr << "[trtmc-perf] Decode:  " << decode_steps << " steps, " << decode_ms << " ms";
    if (decode_steps > 0)
        std::cerr << " (" << std::setprecision(1) << (decode_steps / (decode_ms / 1000.0))
                  << " tok/s, " << std::setprecision(2) << (decode_ms / decode_steps) << " ms/tok)";
    std::cerr << "\n";

    std::cerr << "[trtmc-perf] Total generation: " << total_ms << " ms"
              << " (" << (prefill_tokens + decode_steps) << " tokens)\n";

    if (prof_steps_ > 0) {
        std::cerr << std::setprecision(2);
        std::cerr << "[trtmc-perf] Per-step breakdown (avg over " << prof_steps_ << " steps):\n";
        std::cerr << "[trtmc-perf]   prepare_step:  " << (prof_prepare_ms_ / prof_steps_)
                  << " ms\n";
        std::cerr << "[trtmc-perf]   forward (TRT): " << (prof_forward_ms_ / prof_steps_)
                  << " ms\n";
        std::cerr << "[trtmc-perf]   logits copy:   " << (prof_logits_copy_ms_ / prof_steps_)
                  << " ms\n";
        std::cerr << "[trtmc-perf]   state advance: " << (prof_advance_ms_ / prof_steps_)
                  << " ms\n";

        std::size_t output_bytes = 0;
        for (const auto& info : decoder_->output_info()) {
            std::size_t n = 1;
            for (auto d : info.shape)
                n *= static_cast<std::size_t>(d);
            n *= dtype_size(info.dtype);
            output_bytes += n;
        }
        std::cerr << "[trtmc-perf]   D2H output size: " << std::setprecision(1)
                  << (output_bytes / (1024.0 * 1024.0)) << " MB (" << decoder_->output_info().size()
                  << " tensors)\n";
    }
}

void RecurrentPipeline::run_prefill_chunks(const std::vector<int32_t>& input_ids,
                                           std::vector<float>& logits) {
    // The prefill engine reads and writes the same recurrent state buffers.
    state_->bind_to(*prefill_);
    const auto total = static_cast<int32_t>(input_ids.size());
    for (int32_t start = 0; start < total;) {
        const int32_t rows = std::min(prefill_rows_, total - start);
        TensorMap inputs;
        inputs["token_id"] =
            Tensor{const_cast<int32_t*>(input_ids.data() + start), {rows}, DType::kInt32};
        state_->prepare_step(inputs, rows);
        prefill_->forward_async(inputs);
        state_->advance(rows);
        start += rows;
    }
    prefill_->sync();
    copy_logits(logits, logits_output(*prefill_, config_.vocab_size), config_.vocab_size);
}

void RecurrentPipeline::run_step(int32_t token_id, std::vector<float>& logits) {
    auto t0 = SteadyClock::now();

    TensorMap inputs;

    Tensor token_t;
    token_t.data = &token_id;
    token_t.shape = {1};
    token_t.dtype = DType::kInt32;
    inputs["token_id"] = token_t;

    state_->prepare_step(inputs);

    auto t1 = SteadyClock::now();

    // Use forward_async instead of forward() to avoid downloading
    // all 63 output tensors (140+ MB of state) to CPU every step.
    // Only the logits tensor (~512 KB) needs to reach CPU for sampling.
    decoder_->forward_async(inputs);

    // Resolve logits device pointer + size once on first call.
    if (!logits_device_ptr_) {
        decoder_->sync(); // must sync before first device_ptr query
        logits_device_ptr_ = logits_output(*decoder_, config_.vocab_size);
    }

    // Wait for TRT kernel to finish.
    decoder_->sync();

    auto t2 = SteadyClock::now();

    // D2H logits only (~512 KB). Synchronous cudaMemcpy is faster than
    // cudaMemcpyAsync+sync here because it bypasses stream ordering overhead.
    copy_logits(logits, logits_device_ptr_, config_.vocab_size);

    auto t3 = SteadyClock::now();

    // D2D state copies (present -> state) — async on the CUDA stream.
    state_->advance();

    auto t4 = SteadyClock::now();

    prof_prepare_ms_ += elapsed_ms(t0, t1);
    prof_forward_ms_ += elapsed_ms(t1, t2);
    prof_logits_copy_ms_ += elapsed_ms(t2, t3);
    prof_advance_ms_ += elapsed_ms(t3, t4);
    ++prof_steps_;
}

} // namespace trtmc
