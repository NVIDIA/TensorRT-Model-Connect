/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/cpmant/runtime/model.h"

#include "trtmc/internal/config.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>

namespace trtmc::cpmant {
namespace {

using Clock = std::chrono::steady_clock;

const internal::ConfigField kFields[] = {
    {"max_new_tokens", internal::ConfigKind::I64, std::nullopt,
     "Maximum number of generated tokens (default: up to 16)"},
};

double elapsed_ms(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

} // namespace

CpmAntModel::CpmAntModel(std::unique_ptr<ITrtModule> prefill, std::unique_ptr<ITrtModule> decode,
                         std::unique_ptr<KvCache> cache, RuntimeConfig config,
                         std::vector<std::string> vocab)
    : prefill_(std::move(prefill)), decode_(std::move(decode)), cache_(std::move(cache)),
      config_(config), vocab_(std::move(vocab)) {}

std::vector<internal::TaskInstance> CpmAntModel::task_bindings() {
    return {internal::bind<internal::ITextContinuation>(*this, kFields)};
}

std::int32_t CpmAntModel::step(ITrtModule& module, Span<const std::int32_t> tokens) {
    const auto count = static_cast<std::int32_t>(tokens.size());
    TensorMap inputs;
    inputs["token_id"] = Tensor{const_cast<std::int32_t*>(tokens.data()), {count}, DType::kInt32};
    cache_->prepare(inputs, count);
    const auto outputs = module.forward(inputs);
    const auto found = outputs.find("logits");
    if (found == outputs.end() || found->second.dtype != DType::kFloat32 ||
        found->second.shape != std::vector<std::int64_t>{1, config_.vocab_size} ||
        found->second.data == nullptr)
        throw std::runtime_error("CPM-Ant engine did not return an FP32 logits row");
    const auto* logits = static_cast<const float*>(found->second.data);
    const auto* end = logits + config_.vocab_size;
    if (!std::all_of(logits, end, [](float value) { return std::isfinite(value); }))
        throw std::runtime_error("CPM-Ant returned a nonfinite logit");
    // ID zero is reserved for padding. It is excluded from generation.
    const auto token = std::max_element(logits + 1, end) - logits;
    cache_->commit(count);
    return static_cast<std::int32_t>(token);
}

TextResult CpmAntModel::run(const internal::TextContinuationRequest& request,
                            internal::ConfigView supplied) {
    const auto start = Clock::now();
    std::unique_lock<std::mutex> lock(generation_, std::try_to_lock);
    if (!lock.owns_lock())
        throw std::invalid_argument("CPM-Ant already has an active generation");
    if (!prefill_->ok() || !decode_->ok())
        throw std::runtime_error("CPM-Ant shared execution is unusable");

    const auto* source = std::get_if<Span<const std::int32_t>>(&request.prefix);
    if (source == nullptr)
        throw std::invalid_argument("CPM-Ant requires unpadded token IDs from CpmAntTokenizer");
    const auto available = config_.max_cache_length - config_.prompt_length;
    internal::validate_config(kFields, supplied);
    const auto room =
        static_cast<std::int64_t>(available) -
        static_cast<std::int64_t>(std::min(source->size(), static_cast<std::size_t>(available))) +
        1;
    const auto max_new_tokens =
        internal::config_get<std::int64_t>(supplied, kFields, "max_new_tokens")
            .value_or(std::min<std::int64_t>(16, std::min<std::int64_t>(available, room)));
    if (max_new_tokens <= 0 || max_new_tokens > available ||
        source->size() > static_cast<std::size_t>(available - max_new_tokens + 1))
        throw std::invalid_argument("CPM-Ant prefix and decoding exceed the bundle capacity");
    if (source->empty() || source->data() == nullptr)
        throw std::invalid_argument("CPM-Ant requires a nonempty prefix");
    for (const auto id : *source)
        if (id <= 0 || id >= config_.vocab_size)
            throw std::invalid_argument("CPM-Ant token ID is outside the unpadded vocabulary");

    std::vector<std::int32_t> prompt;
    prompt.reserve(static_cast<std::size_t>(config_.prompt_length) + source->size());
    const auto trained = config_.vocab_size + 2 * config_.prompt_length;
    for (std::int32_t offset = 0; offset < config_.prompt_length; ++offset)
        prompt.push_back(trained + offset);
    prompt.insert(prompt.end(), source->begin(), source->end());
    cache_->reset();

    const auto prefill_start = Clock::now();
    auto token = step(*prefill_, {prompt.data(), prompt.size()});
    const auto decode_start = Clock::now();
    TextResult result;
    for (std::int64_t index = 0; index < max_new_tokens; ++index) {
        result.token_ids.push_back(token);
        if (token == config_.eos_token_id)
            break;
        const auto& piece = vocab_[static_cast<std::size_t>(token)];
        if (token != config_.bos_token_id)
            result.text += piece;
        if (index + 1 < max_new_tokens)
            token = step(*decode_, {&token, 1});
    }
    result.setup_ms = elapsed_ms(start, prefill_start);
    result.prefill_ms = elapsed_ms(prefill_start, decode_start);
    result.decode_ms = elapsed_ms(decode_start, Clock::now());
    return result;
}

} // namespace trtmc::cpmant
