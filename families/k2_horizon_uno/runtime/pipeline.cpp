/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/k2_horizon_uno/runtime/pipeline.h"

#include "families/k2_horizon_uno/runtime/chat_template.h"
#include "families/k2_horizon_uno/runtime/task_config.h"
#include "trtmc/internal/config.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <utility>

namespace trtmc {
namespace {
constexpr std::size_t kMaxRawPrefixBytes = 256 * 1024;

constexpr int32_t kMaximumBlockLength = 8;
constexpr int32_t kVocabSize = 250624;

int32_t checked_size_to_int32(std::size_t value, const char* label) {
    if (value > static_cast<std::size_t>(std::numeric_limits<int32_t>::max()))
        throw std::overflow_error(std::string("K2-Horizon-Uno ") + label + " exceeds int32");
    return static_cast<int32_t>(value);
}

void validate_pipeline_components(const std::unique_ptr<ITrtModule>& lora_decoder,
                                  const std::unique_ptr<ITrtModule>& base_decoder,
                                  const std::unique_ptr<K2HorizonUnoKvCache>& cache) {
    if (!lora_decoder || !lora_decoder->ok() || !base_decoder || !base_decoder->ok())
        throw std::runtime_error("K2HorizonUnoTextGenerationPipeline: invalid decoder module");
    if (lora_decoder->stream() != base_decoder->stream())
        throw std::runtime_error(
            "K2HorizonUnoTextGenerationPipeline: decoders must share a stream");
    if (!cache || !cache->ok())
        throw std::runtime_error("K2HorizonUnoTextGenerationPipeline: invalid native KV cache");
}

void validate_generation_inputs(const std::vector<int32_t>& token_ids, int32_t max_new_tokens) {
    if (max_new_tokens > 0 && token_ids.empty())
        throw std::invalid_argument("K2-Horizon-Uno generation requires a nonempty prompt");
    for (int32_t token : token_ids) {
        if (token < 0 || token >= kVocabSize)
            throw std::invalid_argument("K2-Horizon-Uno token is outside the vocabulary");
    }
}

} // namespace

K2HorizonUnoTextGenerationPipeline::K2HorizonUnoTextGenerationPipeline(
    std::unique_ptr<ITrtModule> lora_decoder, std::unique_ptr<ITrtModule> base_decoder,
    std::unique_ptr<K2HorizonUnoKvCache> cache, std::shared_ptr<ITokenizer> tokenizer,
    std::string primary_task)
    : lora_decoder_(std::move(lora_decoder)), base_decoder_(std::move(base_decoder)),
      cache_(std::move(cache)), tokenizer_(std::move(tokenizer)),
      primary_task_(std::move(primary_task)) {
    validate_pipeline_components(lora_decoder_, base_decoder_, cache_);
    const auto maximum = base_decoder_->input_profile_shape(
        "token_id", base_decoder_->profile_idx(), ProfileShapeSelector::kMax);
    if (maximum.size() != 1 || maximum.front() < 1)
        throw std::runtime_error("K2HorizonUnoTextGenerationPipeline: invalid base token profile");
    // A larger base profile is fine, but one cache call takes at most kMaximumCallRows rows.
    prompt_rows_ = static_cast<int32_t>(
        std::min<int64_t>(maximum.front(), K2HorizonUnoKvCache::kMaximumCallRows));
    // The engine has no data-dependent shapes or host reads, so a call is a
    // fixed kernel sequence for its row count and a context can replay it as
    // a CUDA graph; a context keeps one graph and recaptures when its row
    // count changes. Draft calls keep 8 rows (fewer only in the last cycle),
    // so the LoRA context replays its graph. The base context changes row
    // count in every request (prompt chunks of 8, k and 1 rows, then verify
    // blocks); a recapture (2 to 13 ms) costs more than the replay saves on it
    // (about 0.2 ms per call), so it runs without a graph.
    lora_decoder_->enable_cuda_graph();
}

std::vector<internal::TaskInstance> K2HorizonUnoTextGenerationPipeline::task_bindings() {
    return {internal::bind<internal::ITextContinuation>(*this, k2_horizon_uno::fields)};
}
TextResult K2HorizonUnoTextGenerationPipeline::run(const internal::TextContinuationRequest& request,
                                                   internal::ConfigView options) {
    const auto cfg = k2_horizon_uno::task_config(options);
    if (cfg.eos_token_id >= kVocabSize || (cfg.use_chat_template && cfg.eos_token_id >= 0))
        throw internal::ConfigError("invalid Uno EOS override for the requested mode");
    if (const auto* text = std::get_if<std::string_view>(&request.prefix)) {
        if (text->size() > kMaxRawPrefixBytes)
            throw std::invalid_argument("Uno raw prefix exceeds 256 KiB");
        if (!text->empty() && !text->data())
            throw std::invalid_argument("Uno text prefix has no storage");
        return generate(std::string(*text), cfg);
    }
    if (cfg.use_chat_template)
        throw internal::ConfigError("Uno token-ID prefixes must already contain any chat framing");
    const auto ids = std::get<Span<const int32_t>>(request.prefix);
    const auto capacity = static_cast<size_t>(cache_->max_length());
    if (ids.size() > capacity || static_cast<size_t>(cfg.max_new_tokens) > capacity - ids.size())
        throw internal::ConfigError("Uno prefix and generation exceed the cache capacity");
    if (!ids.empty() &&
        (!ids.data() || reinterpret_cast<std::uintptr_t>(ids.data()) % alignof(int32_t)))
        throw std::invalid_argument("Uno token IDs require aligned storage");
    std::vector<int32_t> prefix;
    if (!ids.empty())
        prefix.assign(ids.begin(), ids.end());
    return continue_encoded(prefix, cfg);
}

TextResult K2HorizonUnoTextGenerationPipeline::generate(const std::string& prompt,
                                                        const TextGenerationConfig& cfg) {
    (void)k2_horizon_uno_resolve_generate_config(cfg);
    if (!tokenizer_)
        throw std::runtime_error("K2HorizonUnoTextGenerationPipeline: no tokenizer configured");
    if (cfg.use_chat_template && cfg.eos_token_id >= 0) {
        throw std::invalid_argument(
            "K2-Horizon-Uno chat requires the publisher EOS set from the bundle");
    }

    const std::string effective_prompt =
        cfg.use_chat_template ? k2_horizon_uno_apply_chat_template(
                                    kK2HorizonUnoPublisherChatTemplateFormat, prompt, "high")
                              : prompt;
    const auto input_ids = tokenizer_->encode(effective_prompt);
    return continue_encoded(input_ids, cfg);
}
TextResult
K2HorizonUnoTextGenerationPipeline::continue_encoded(const std::vector<int32_t>& input_ids,
                                                     const TextGenerationConfig& cfg) {
    if (!tokenizer_)
        throw std::runtime_error("Uno requires its bundled tokenizer");
    const std::lock_guard lock(generation_mutex_);
    last_setup_ms_ = 0.0;
    auto generated = generate_from_ids(input_ids, cfg);
    std::vector<int32_t> new_tokens(generated.token_ids.begin() +
                                        static_cast<std::ptrdiff_t>(input_ids.size()),
                                    generated.token_ids.end());
    TextResult result{tokenizer_->decode(new_tokens), std::move(new_tokens), generated.prefill_ms,
                      generated.decode_ms};
    result.setup_ms = last_setup_ms_;
    log_decode_receipt(generated.stats);
    return result;
}

K2HorizonUnoTextGenerationPipeline::TimedGenResult
K2HorizonUnoTextGenerationPipeline::generate_from_ids(const std::vector<int32_t>& input_ids,
                                                      const TextGenerationConfig& cfg) {
    const auto resolved = k2_horizon_uno_resolve_generate_config(cfg);
    validate_generation_inputs(input_ids, cfg.max_new_tokens);
    // Validate request overrides before resetting state or executing the engine.
    (void)effective_eos_ids(cfg);
    // The current seed is not cached, so linear verification reaches at most
    // prompt_tokens + max_new_tokens, including its transient lookahead row.
    if (input_ids.size() > static_cast<std::size_t>(cache_->max_length()) ||
        static_cast<std::size_t>(cfg.max_new_tokens) >
            static_cast<std::size_t>(cache_->max_length()) - input_ids.size()) {
        throw internal::ConfigError(
            "K2-Horizon-Uno prompt and generation exceed fixed KV capacity");
    }

    if (cfg.max_new_tokens == 0) {
        TimedGenResult result;
        result.token_ids = input_ids;
        result.stats.mode = resolved.mode;
        result.stats.block_length = resolved.block_length;
        return result;
    }
    if (resolved.mode == K2HorizonUnoGenerationMode::kAutoregressive)
        return generate_ar(input_ids, cfg, resolved);
    return generate_linear_psi_spec(input_ids, cfg, resolved);
}

K2HorizonUnoTextGenerationPipeline::TimedGenResult K2HorizonUnoTextGenerationPipeline::generate_ar(
    const std::vector<int32_t>& input_ids, const TextGenerationConfig& cfg,
    const K2HorizonUnoResolvedGenerateConfig& resolved) {
    using Clock = std::chrono::steady_clock;
    reset_generation_context();
    std::vector<float> logits;
    const auto prefill_start = Clock::now();
    run_prefill(input_ids, logits);
    const auto prefill_end = Clock::now();

    const auto eos_ids = effective_eos_ids(cfg);
    std::vector<int32_t> output = input_ids;
    DecodeStats stats;
    stats.mode = resolved.mode;
    stats.block_length = 1;
    const auto decode_start = Clock::now();
    for (int32_t generated = 0; generated < cfg.max_new_tokens; ++generated) {
        const int32_t token = k2_horizon_uno_argmax_rows(logits.data(), 1, kVocabSize).front();
        output.push_back(token);
        ++stats.committed_tokens;
        if (k2_horizon_uno_is_eos(eos_ids, token))
            break;
        if (generated + 1 < cfg.max_new_tokens) {
            run_block({token}, {0.0F}, logits);
            ++stats.forwards;
        }
    }
    const auto decode_end = Clock::now();
    return TimedGenResult{
        std::move(output),
        std::chrono::duration<double, std::milli>(prefill_end - prefill_start).count(),
        std::chrono::duration<double, std::milli>(decode_end - decode_start).count(), stats};
}

K2HorizonUnoTextGenerationPipeline::TimedGenResult
K2HorizonUnoTextGenerationPipeline::generate_linear_psi_spec(
    const std::vector<int32_t>& input_ids, const TextGenerationConfig& cfg,
    const K2HorizonUnoResolvedGenerateConfig& resolved) {
    using Clock = std::chrono::steady_clock;
    reset_generation_context();
    std::vector<float> logits;
    const auto prefill_start = Clock::now();
    run_prefill(input_ids, logits);
    const auto prefill_end = Clock::now();

    const auto eos_ids = effective_eos_ids(cfg);
    std::vector<int32_t> output = input_ids;
    DecodeStats stats;
    stats.mode = resolved.mode;
    stats.block_length = resolved.block_length;
    const auto decode_start = Clock::now();
    int32_t seed_token = k2_horizon_uno_argmax_rows(logits.data(), 1, kVocabSize).front();
    output.push_back(seed_token);
    ++stats.committed_tokens;
    int32_t generated_tokens = 1;

    while (generated_tokens < cfg.max_new_tokens && !k2_horizon_uno_is_eos(eos_ids, seed_token)) {
        const int32_t remaining = cfg.max_new_tokens - generated_tokens;
        const int32_t block_length = std::min(resolved.block_length, remaining);
        const int32_t cycle_start = cache_->position();

        std::vector<int32_t> draft{seed_token};
        auto noise = k2_horizon_uno_deterministic_uniform_noise(
            input_ids, generated_tokens, seed_token,
            checked_size_to_int32(output.size(), "sequence length"), block_length - 1, kVocabSize);
        draft.insert(draft.end(), noise.begin(), noise.end());
        run_block(draft, k2_horizon_uno_draft_lora_mask(block_length), logits);
        ++stats.forwards;
        auto proposals = k2_horizon_uno_argmax_rows(logits.data(), block_length, kVocabSize);

        // Draft K/V for the seed is valid base-model state; noise suffix rows
        // are temporary and become invisible before verification.
        cache_->rollback(cycle_start + 1);
        run_block(proposals, std::vector<float>(static_cast<std::size_t>(block_length), 0.0F),
                  logits);
        ++stats.forwards;
        const auto verifier = k2_horizon_uno_argmax_rows(logits.data(), block_length, kVocabSize);

        auto decision = k2_horizon_uno_decide_greedy_commit(proposals, verifier);
        if (decision.all_draft_tokens_accepted && block_length > 1)
            ++stats.lookaheads;
        k2_horizon_uno_truncate_commit(decision.tokens, static_cast<std::size_t>(remaining),
                                       eos_ids);
        if (decision.tokens.empty())
            throw std::runtime_error("K2-Horizon-Uno produced an empty verified commit");

        cache_->rollback(k2_horizon_uno_retained_kv_position(cycle_start, decision.tokens.size()));
        generated_tokens += checked_size_to_int32(decision.tokens.size(), "commit length");
        stats.committed_tokens += checked_size_to_int32(decision.tokens.size(), "commit length");
        output.insert(output.end(), decision.tokens.begin(), decision.tokens.end());
        seed_token = decision.tokens.back();
    }

    const auto decode_end = Clock::now();
    return TimedGenResult{
        std::move(output),
        std::chrono::duration<double, std::milli>(prefill_end - prefill_start).count(),
        std::chrono::duration<double, std::milli>(decode_end - decode_start).count(), stats};
}

void K2HorizonUnoTextGenerationPipeline::reset_generation_context() {
    const auto start = std::chrono::steady_clock::now();
    cache_->reset();
    lora_decoder_->reset_execution_context();
    base_decoder_->reset_execution_context();
    cache_->bind_to(*lora_decoder_);
    cache_->bind_to(*base_decoder_);
    last_setup_ms_ =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

void K2HorizonUnoTextGenerationPipeline::run_prefill(const std::vector<int32_t>& input_ids,
                                                     std::vector<float>& logits) {
    // Every prompt row but the last only fills the KV cache, in chunks of up to
    // the base profile's maximum rows.
    const std::size_t chunk = static_cast<std::size_t>(prompt_rows_);
    std::size_t offset = 0;
    while (input_ids.size() - offset > 1) {
        const std::size_t rows = std::min(chunk, input_ids.size() - offset - 1);
        run_prompt_rows(input_ids.data() + offset, static_cast<int32_t>(rows));
        offset += rows;
    }
    // Keep the final row isolated because seed selection consumes logits row zero.
    run_block({input_ids[offset]}, {0.0F}, logits);
}

void K2HorizonUnoTextGenerationPipeline::run_prompt_rows(const int32_t* token_ids, int32_t rows) {
    TensorMap inputs;
    inputs["token_id"] = Tensor{const_cast<int32_t*>(token_ids), {rows}, DType::kInt32};
    float empty_mask = 0.0F;
    inputs["lora_mask"] = Tensor{&empty_mask, {int64_t{0}}, DType::kFloat32};
    cache_->prepare_block(inputs, rows);
    base_decoder_->forward_async(inputs);
    base_decoder_->sync();
    cache_->advance(rows);
}

void K2HorizonUnoTextGenerationPipeline::run_block(const std::vector<int32_t>& token_ids,
                                                   const std::vector<float>& lora_mask,
                                                   std::vector<float>& logits) {
    if (token_ids.empty() || token_ids.size() != lora_mask.size() ||
        token_ids.size() > static_cast<std::size_t>(kMaximumBlockLength)) {
        throw std::invalid_argument("K2-Horizon-Uno block input contract is invalid");
    }
    const int32_t rows = checked_size_to_int32(token_ids.size(), "block length");
    // An all-zero mask adds nothing, so those calls skip the LoRA branch: the
    // base profile takes an empty mask.
    const bool uses_lora = k2_horizon_uno_mask_uses_lora(lora_mask);
    ITrtModule& decoder = uses_lora ? *lora_decoder_ : *base_decoder_;
    TensorMap inputs;
    inputs["token_id"] = Tensor{const_cast<int32_t*>(token_ids.data()), {rows}, DType::kInt32};
    inputs["lora_mask"] = Tensor{
        const_cast<float*>(lora_mask.data()), {uses_lora ? rows : int64_t{0}}, DType::kFloat32};
    cache_->prepare_block(inputs, rows);

    const TensorMap outputs = decoder.forward(inputs);
    const auto found = outputs.find("logits");
    if (found == outputs.end() || !found->second.data ||
        reinterpret_cast<std::uintptr_t>(found->second.data) % alignof(float) ||
        found->second.dtype != DType::kFloat32 ||
        found->second.shape != std::vector<int64_t>{rows, kVocabSize}) {
        throw std::runtime_error(
            "K2-Horizon-Uno engine must return float32 full logits [S,vocab_size]");
    }
    const auto count = static_cast<std::size_t>(rows) * static_cast<std::size_t>(kVocabSize);
    logits.resize(count);
    std::memcpy(logits.data(), found->second.data, count * sizeof(float));
    cache_->advance(rows);
}

std::vector<int32_t>
K2HorizonUnoTextGenerationPipeline::effective_eos_ids(const TextGenerationConfig& cfg) const {
    std::vector<int32_t> result = cfg.eos_token_id >= 0 ? std::vector<int32_t>{cfg.eos_token_id}
                                                        : std::vector<int32_t>{1, 250019};
    k2_horizon_uno_validate_eos_token_ids(result, kVocabSize);
    return result;
}

void K2HorizonUnoTextGenerationPipeline::log_decode_receipt(const DecodeStats& stats) const {
    std::cerr << k2_horizon_uno_format_decode_receipt(stats.mode, stats.block_length,
                                                      "deterministic_uniform", stats.forwards,
                                                      stats.committed_tokens, stats.lookaheads)
              << '\n';
}

} // namespace trtmc
