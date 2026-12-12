/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/hrm_text/runtime/pipeline.h"

#include "trtmc/internal/config.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace trtmc::hrm_text {
namespace {
Tensor tensor(void* data, std::vector<std::int64_t> shape, DType dtype) {
    Tensor value;
    value.data = data;
    value.shape = std::move(shape);
    value.dtype = dtype;
    return value;
}
} // namespace

Pipeline::Pipeline(std::unique_ptr<ITrtModule> model, std::unique_ptr<ITokenizer> tokenizer,
                   Config config)
    : model_(std::move(model)), tokenizer_(std::move(tokenizer)), config_(config) {
    if (!model_ || !model_->ok() || !tokenizer_ || config_.vocab_size <= 0 ||
        config_.max_sequence_length < 2 || config_.pad_token_id < 0 ||
        config_.pad_token_id >= config_.vocab_size || config_.bos_token_id < 0 ||
        config_.bos_token_id >= config_.vocab_size || config_.eos_token_id < 0 ||
        config_.eos_token_id >= config_.vocab_size)
        throw std::invalid_argument("hrm_text invalid recurrent model geometry");
}

TextResult Pipeline::generate(const std::string& prompt, const TextGenerationConfig& request) {
    return generate_impl(prompt, request, request.max_new_tokens <= 0);
}

TextResult Pipeline::generate_with_default_limit(const std::string& prompt,
                                                 TextGenerationConfig request) {
    return generate_impl(prompt, request, true);
}

TextResult Pipeline::generate_impl(const std::string& prompt, const TextGenerationConfig& request,
                                   bool use_default_limit) {
    if (request.top_k != 1 || request.repetition_penalty != 1.0F || request.use_chat_template ||
        !request.system_prompt.empty() || !request.lora_adapter_id.empty() ||
        request.source_language_token_id >= 0 || request.forced_bos_token_id >= 0 ||
        (request.text_generation_mode != "auto" && request.text_generation_mode != "raw"))
        throw internal::ConfigError(
            "hrm_text supports raw greedy generation with a bidirectional prompt");
    constexpr std::size_t kMaximumPromptBytes = 64 * 1024;
    if (prompt.size() > kMaximumPromptBytes ||
        (!use_default_limit && request.max_new_tokens >= config_.max_sequence_length))
        throw internal::ConfigError("hrm_text request exceeds the prompt or generation capacity");
    auto sequence = tokenizer_->encode(prompt);
    if (sequence.empty())
        sequence.push_back(config_.bos_token_id);
    const auto prefix = sequence.size();
    const auto capacity = config_.max_sequence_length;
    if (prefix >= static_cast<std::size_t>(capacity))
        throw internal::ConfigError("hrm_text prompt leaves no capacity for generation");
    const auto remaining = capacity - static_cast<std::int32_t>(prefix);
    const auto limit =
        use_default_limit ? std::min(remaining, default_max_new_tokens()) : request.max_new_tokens;
    if (limit > remaining)
        throw internal::ConfigError("hrm_text request exceeds the bundle sequence capacity");
    if (std::any_of(sequence.begin(), sequence.end(),
                    [this](auto id) { return id < 0 || id >= config_.vocab_size; }) ||
        request.eos_token_id >= config_.vocab_size)
        throw internal::ConfigError("hrm_text invalid token ID");
    const auto eos = request.eos_token_id >= 0 ? request.eos_token_id : config_.eos_token_id;
    const std::lock_guard<std::mutex> lock(generation_mutex_);
    TextResult result;
    for (std::int32_t index = 0; index < limit; ++index) {
        std::vector<std::int32_t> ids(capacity, config_.pad_token_id);
        std::copy(sequence.begin(), sequence.end(), ids.begin());
        std::vector<float> mask(static_cast<std::size_t>(capacity) * capacity, -1e9F);
        for (std::int32_t query = 0; query < capacity; ++query)
            for (std::size_t key = 0; key < sequence.size(); ++key)
                if ((static_cast<std::size_t>(query) < prefix && key < prefix) ||
                    key <= static_cast<std::size_t>(query))
                    mask[static_cast<std::size_t>(query) * capacity + key] = 0.0F;
        auto last = static_cast<std::int32_t>(sequence.size() - 1);
        const auto outputs = model_->forward({
            {"input_ids", tensor(ids.data(), {capacity}, DType::kInt32)},
            {"attention_mask", tensor(mask.data(), {1, capacity, capacity}, DType::kFloat32)},
            {"last_position", tensor(&last, {1}, DType::kInt32)},
        });
        const auto found = outputs.find("logits");
        if (found == outputs.end() || !found->second.data ||
            found->second.dtype != DType::kFloat32 ||
            found->second.shape != std::vector<std::int64_t>{1, config_.vocab_size})
            throw std::runtime_error("hrm_text invalid recurrent model logits");
        const auto* logits = static_cast<const float*>(found->second.data);
        if (!std::all_of(logits, logits + config_.vocab_size,
                         [](float value) { return std::isfinite(value); }))
            throw std::runtime_error("hrm_text nonfinite logits");
        const auto next = static_cast<std::int32_t>(
            std::max_element(logits, logits + config_.vocab_size) - logits);
        result.token_ids.push_back(next);
        if (next == eos)
            break;
        sequence.push_back(next);
    }
    result.text = tokenizer_->decode(result.token_ids);
    return result;
}

} // namespace trtmc::hrm_text
