/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/llama/runtime/speculative/pipeline.h"

#include "families/llama/runtime/chat_templates.h"
#include "families/llama/runtime/plugin_helpers.h"
#include "families/llama/runtime/speculative/eagle3.h"
#include "families/llama/runtime/task_config.h"
#include "trtmc/internal/config.h"

#include <algorithm>
#include <chrono>
#include <numeric>
#include <stdexcept>

namespace trtmc::llama::speculative {
namespace {
void checked(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}
std::vector<std::int32_t> chain(int rows) {
    std::vector<std::int32_t> parents(rows);
    std::iota(parents.begin(), parents.end(), -1);
    return parents;
}

template <typename T>
std::vector<T> slice(const std::vector<T>& source, std::size_t start, std::size_t end) {
    if (start > end || end > source.size())
        throw std::out_of_range("speculative feature slice");
    return {source.begin() + start, source.begin() + end};
}

std::vector<int32_t> checked_stop_tokens(const nlohmann::json& value, int32_t vocabulary) {
    std::vector<int32_t> ids;
    auto append = [&](const nlohmann::json& entry) {
        auto id = checked_bundle_int32(entry, "stop token");
        if (id < 0 || id >= vocabulary)
            throw std::invalid_argument("EAGLE3 stop token outside the target vocabulary");
        ids.push_back(id);
    };
    if (value.is_array()) {
        for (const auto& entry : value)
            append(entry);
    } else {
        append(value);
    }
    return ids;
}

double elapsed(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
        .count();
}
} // namespace

Pipeline::Pipeline(const FamilyContext& context) {
    primary_ = context.reader.info().task;
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("speculative prototype uses the bundle's fixed KV capacity");
    manifest_ = nlohmann::json::parse(require_text_section(context.reader, "speculative.json"));
    if (manifest_.at("version") != 1 || manifest_.at("method") != "eagle3")
        throw std::invalid_argument("unsupported speculative bundle version or method");
    auto target = Contract::parse(manifest_.at("target"));
    auto draft = Contract::parse(manifest_.at("draft"));
    if (target.draft || !draft.draft || target.capacity != draft.capacity ||
        target.feature_width != draft.feature_width || target.hidden != draft.hidden)
        throw std::invalid_argument("incompatible target/draft contracts");
    depth_ = checked_bundle_int32(manifest_.at("draft_depth"), "draft_depth");
    if (depth_ < 1 || depth_ > (INT32_MAX - 1) / 2 ||
        depth_ >= target.query_limit(Phase::kDecode) || depth_ >= draft.query_limit(Phase::kDecode))
        throw std::invalid_argument("draft depth exceeds compiled query profile");
    const auto& target_config = manifest_.at("target_config");
    bos_ = checked_bundle_int32(target_config.at("bos_token_id"), "bos_token_id");
    if (bos_ < 0 || bos_ >= target.vocab)
        throw std::invalid_argument("EAGLE3 BOS outside the target vocabulary");
    eos_ = checked_stop_tokens(target_config.at("eos_token_id"), target.vocab);
    if (manifest_.contains("stop_token_ids")) {
        if (!manifest_.at("stop_token_ids").is_array())
            throw std::invalid_argument("EAGLE3 stop_token_ids must be an array");
        eos_ = checked_stop_tokens(manifest_.at("stop_token_ids"), target.vocab);
    }
    auto load = [&](const char* section, Contract contract, const std::string& label) {
        const auto plan = require_section(context.reader, section);
        const auto selection_plan = require_section(
            context.reader, contract.draft ? "draft_selection.plan" : "target_selection.plan");
        auto selection =
            load_engine(context.backend, selection_plan, (label + " selection").c_str());
        if (contract.profiles.empty())
            return std::make_unique<Engine>(load_engine(context.backend, plan, label.c_str()),
                                            contract, std::move(selection));
        auto dual = context.backend.create_dual_profile_modules(plan.data(), plan.size(), {});
        if (!dual.prefill || !dual.decode || !dual.prefill->ok() || !dual.decode->ok())
            throw std::runtime_error("could not create prefill/decode contexts for " + label);
        dual.prefill->set_timing_label(label + " prefill");
        dual.decode->set_timing_label(label + " decode");
        return std::make_unique<Engine>(std::move(dual.decode), contract, std::move(selection),
                                        std::move(dual.prefill));
    };
    target_ = load("target.plan", target, "llama target");
    draft_ = load("draft.plan", draft, "eagle3 draft");
    if (!manifest_.contains("device_policy") || manifest_.at("device_policy").at("version") != 1)
        throw std::invalid_argument("EAGLE3 requires device policy v1; rebuild the bundle");
    eagle3_ = std::make_unique<Eagle3>(context, *target_, *draft_, depth_);
    prompt_features_ =
        DeviceTensor({target.capacity, target.feature_width}, DType::kFloat16, target_->stream());
    if (!prompt_features_.ok())
        throw std::runtime_error("could not allocate prompt conditioning storage");
    tokenizer_ = create_tokenizer(context.reader);
    if (context.reader.find_section("chat_template.jinja"))
        template_format_ = llama_detect_chat_template_format(
            require_text_section(context.reader, "chat_template.jinja"));
}

TextResult Pipeline::generate(const std::string& prompt, const TextGenerationConfig& config) {
    if (config.repetition_penalty != 1.0F)
        throw std::invalid_argument("EAGLE3 does not implement repetition penalties");
    const auto& mode = config.text_generation_mode;
    if (mode != "auto" && mode != "eagle3" && mode != "autoregressive")
        throw std::invalid_argument("expected auto, eagle3, or autoregressive generation mode");
    auto ids = encode(prompt, config);
    return generate_ids(ids, config.max_new_tokens, mode != "autoregressive", false, 2,
                        llama_sampling_params_from_config(config, eos_));
}

std::vector<int32_t> Pipeline::encode(const std::string& prompt,
                                      const TextGenerationConfig& config) {
    const auto text =
        config.use_chat_template && !template_format_.empty()
            ? llama_apply_chat_template(template_format_, prompt, config.enable_thinking)
            : prompt;
    auto ids = tokenizer_->encode(text);
    if (ids.size() > 1 && ids[0] == bos_ && ids[1] == bos_)
        ids.erase(ids.begin());
    return ids;
}

namespace {
Span<const internal::ConfigField> speculative_fields() {
    static const auto fields = [] {
        std::vector<internal::ConfigField> result;
        for (auto field : llama::task_fields(true)) {
            if (field.name == "stop_check_interval" || field.name == "stop_on_boxed_answer")
                continue;
            if (field.name == "generation_mode")
                field.description =
                    "auto and eagle3 use the draft engine; autoregressive uses the target only";
            if (field.name == "repetition_penalty")
                field.description = "EAGLE3 supports only the neutral penalty 1";
            result.push_back(field);
        }
        result.push_back({"draft_width", internal::ConfigKind::I64, std::int64_t{2},
                          "One-child chain or two-child draft tree within the compiled profiles"});
        result.push_back({"ignore_eos", internal::ConfigKind::Bool, false,
                          "Continue to the requested limit after an EOS"});
        return result;
    }();
    return {fields.data(), fields.size()};
}
} // namespace

std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::ITextContinuation>(*this, speculative_fields())};
}
TextResult Pipeline::run(const internal::TextContinuationRequest& input,
                         internal::ConfigView options) {
    const auto fields = speculative_fields();
    auto cfg = llama::task_config(options, true, fields);
    cfg.max_new_tokens = continuation_budget(cfg.max_new_tokens);
    const auto width = *internal::config_get<std::int64_t>(options, fields, "draft_width");
    const auto ignore_eos = *internal::config_get<bool>(options, fields, "ignore_eos");
    if (width < 1 || width > 2 ||
        depth_ > (target_->contract().query_limit(Phase::kDecode) - 1) / width)
        throw internal::ConfigError("Llama draft width exceeds the compiled EAGLE3 profile");
    const auto& mode = cfg.text_generation_mode;
    if ((mode != "auto" && mode != "eagle3" && mode != "autoregressive") ||
        cfg.repetition_penalty != 1.0F || cfg.stop_on_boxed_answer ||
        cfg.eos_token_id >= target_->contract().vocab)
        throw internal::ConfigError("unsupported Llama EAGLE3 generation control");
    std::vector<int32_t> ids;
    if (const auto* text = std::get_if<std::string_view>(&input.prefix)) {
        if (!text->empty() && !text->data())
            throw std::invalid_argument("missing Llama EAGLE3 prompt");
        const auto content = llama_user_content(*text, template_format_, cfg.use_chat_template);
        tokenizer_->validate_input_size(content.size(), target_->contract().capacity);
        ids = encode(std::string(content), cfg);
    } else {
        ids = llama::token_prefix(std::get<Span<const int32_t>>(input.prefix),
                                  target_->contract().capacity, target_->contract().vocab,
                                  cfg.use_chat_template);
    }
    if (std::any_of(ids.begin(), ids.end(),
                    [&](int32_t id) { return id < 0 || id >= target_->contract().vocab; }))
        throw std::invalid_argument("Llama EAGLE3 prefix contains an out-of-vocabulary ID");
    return generate_ids(ids, cfg.max_new_tokens, mode != "autoregressive", ignore_eos,
                        static_cast<int>(width), llama_sampling_params_from_config(cfg, eos_));
}

void apply_greedy_stops(Acceptance& accepted, const LlamaSamplingParams& sampling) {
    const auto stop = std::find_if(accepted.emitted.begin(), accepted.emitted.end(),
                                   [&](int32_t id) { return llama_is_eos_token(sampling, id); });
    if (stop != accepted.emitted.end()) {
        accepted.emitted.erase(stop + 1, accepted.emitted.end());
        accepted.stopped = true;
    }
}

TextResult Pipeline::generate_ids(const std::vector<std::int32_t>& prompt, int count,
                                  bool speculative, bool ignore_eos, int draft_width,
                                  const LlamaSamplingParams& sampling) {
    const std::lock_guard<std::mutex> lock(mutex_);
    auto params = sampling;
    if (params.eos_token_id < 0 && params.eos_token_ids.empty())
        params.eos_token_ids = eos_;
    // The greedy TensorRT policy embeds the checkpoint EOS list. When a caller
    // selects another list, let it verify the whole chunk and honor the request
    // on the already-returned token IDs before exposing the result.
    const bool request_stops = !ignore_eos && params.eos_token_ids != eos_;
    const bool sampled =
        params.temperature > 0 && params.top_p > 0 &&
        (params.top_k != 1 || params.top_p < 1 || params.min_p > 0 || params.seed >= 0);
    auto sampler = create_llama_sampler(params);
    sampler->reset();
    const auto& tc = target_->contract();
    if (draft_width < 1 || draft_width > 2 ||
        depth_ > (tc.query_limit(Phase::kDecode) - 1) / draft_width)
        throw std::invalid_argument(
            "prototype supports a chain or a two-child tree within the query profile");
    if (prompt.empty() || count < 0 || prompt.size() > static_cast<std::size_t>(tc.capacity) ||
        static_cast<std::size_t>(count) > static_cast<std::size_t>(tc.capacity) - prompt.size())
        throw internal::ConfigError("prompt and output exceed speculative cache capacity");
    for (auto id : prompt) {
        if (id < 0 || id >= tc.vocab)
            throw std::invalid_argument("prompt token is outside the target vocabulary");
    }
    accepted_lengths_.clear();
    TextResult result;
    if (count == 0)
        return result;
    target_->reset();
    draft_->reset();
    const auto prefill_start = std::chrono::steady_clock::now();
    StepResult target_result;
    for (int start = 0; start < static_cast<int>(prompt.size());) {
        const int rows =
            std::min(tc.query_limit(Phase::kPrefill), static_cast<int>(prompt.size()) - start);
        target_result =
            target_->run(Phase::kPrefill, slice(prompt, start, start + rows), start, chain(rows),
                         false, {}, {}, sampled && start + rows == static_cast<int>(prompt.size()));
        if (speculative)
            checked(cudaMemcpyAsync(static_cast<std::uint16_t*>(prompt_features_.data()) +
                                        std::size_t(start) * tc.feature_width,
                                    target_result.features.data,
                                    std::size_t(rows) * tc.feature_width * 2,
                                    cudaMemcpyDeviceToDevice, target_->stream()));
        start += rows;
    }
    int root = sampled ? target_result.sample(*sampler, params) : target_result.token();
    auto emit = [&](int token) {
        if (static_cast<int>(result.token_ids.size()) >= count)
            return false;
        result.token_ids.push_back(token);
        return static_cast<int>(result.token_ids.size()) < count &&
               (ignore_eos || !llama_is_eos_token(params, token));
    };
    bool more = emit(root);
    if (speculative) {
        // Prompt accumulation follows each target call on its own stream.
        // Complete it before a potentially different draft stream reads it.
        checked(cudaStreamSynchronize(target_->stream()));
        if (more)
            eagle3_->prefill(prompt, root,
                             {static_cast<const std::uint16_t*>(prompt_features_.data()),
                              static_cast<int>(prompt.size()), tc.feature_width});
    }
    result.prefill_ms = elapsed(prefill_start);
    const auto decode_start = std::chrono::steady_clock::now();
    int committed = static_cast<int>(prompt.size());
    while (more) {
        if (!speculative) {
            target_result =
                target_->run(Phase::kDecode, {root}, committed++, {-1}, false, {}, {}, sampled);
            root = sampled ? target_result.sample(*sampler, params) : target_result.token();
            more = emit(root);
            continue;
        }
        const auto remaining = count - static_cast<int>(result.token_ids.size());
        Acceptance accepted;
        if (sampled) {
            accepted = eagle3_->sample(root, committed, remaining, draft_width, ignore_eos,
                                       *sampler, params);
        } else {
            eagle3_->propose_and_verify(root, committed, remaining, draft_width,
                                        ignore_eos || request_stops);
            accepted = eagle3_->accept(committed);
            if (request_stops)
                apply_greedy_stops(accepted, params);
        }
        accepted_lengths_.push_back(accepted.length - 1);
        result.token_ids.insert(result.token_ids.end(), accepted.emitted.begin(),
                                accepted.emitted.end());
        more = !accepted.stopped;
        if (!more)
            break;
        root = accepted.emitted.back();
        if (!sampled)
            eagle3_->feedback(accepted.length);
        committed += accepted.length;
    }
    if (speculative)
        eagle3_->finish();
    result.decode_ms = elapsed(decode_start);
    result.text = tokenizer_->decode(result.token_ids);
    return result;
}
} // namespace trtmc::llama::speculative
