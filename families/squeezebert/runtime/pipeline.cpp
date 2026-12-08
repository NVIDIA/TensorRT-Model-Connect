/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/squeezebert/runtime/pipeline.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace trtmc::squeezebert {
namespace {

constexpr char token_output[] = "last_hidden_state";
constexpr char pooled_output[] = "pooler_output";

void require_tensor(const std::vector<TensorInfo>& tensors, std::string_view name, DType dtype,
                    const std::vector<int64_t>& shape) {
    const auto matches = [&](const TensorInfo& info) {
        return info.name == name && info.dtype == dtype && info.shape == shape;
    };
    if (std::count_if(tensors.begin(), tensors.end(), matches) != 1) {
        throw std::runtime_error("unexpected SqueezeBERT engine binding: " + std::string(name));
    }
}

void require_empty(internal::ConfigView config) {
    if (!config.empty()) {
        throw internal::ConfigError("SqueezeBERT has no runtime options");
    }
}

} // namespace

Pipeline::Pipeline(std::unique_ptr<ITrtModule> encoder, Tokenizer tokenizer, RuntimeConfig config,
                   std::string primary_task)
    : encoder_(std::move(encoder)), tokenizer_(std::move(tokenizer)), config_(config),
      primary_task_(std::move(primary_task)) {
    if (!encoder_ || !encoder_->ok()) {
        throw std::runtime_error("SqueezeBERT engine failed to load");
    }
    const auto inputs = encoder_->input_info();
    const auto outputs = encoder_->output_info();
    if (inputs.size() != 2 || outputs.size() != 2) {
        throw std::runtime_error("unexpected SqueezeBERT engine binding count");
    }
    require_tensor(inputs, "input_ids", DType::kInt32, {config_.max_sequence_length});
    require_tensor(inputs, "attention_mask", DType::kInt32, {config_.max_sequence_length});
    require_tensor(outputs, token_output, DType::kFloat32,
                   {config_.max_sequence_length, config_.hidden_size});
    require_tensor(outputs, pooled_output, DType::kFloat32, {config_.hidden_size});
}

std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    if (primary_task_ == internal::ITextToPooledFeatures::kTask) {
        return {internal::bind<internal::ITextToPooledFeatures>(*this)};
    }
    return {internal::bind<internal::ITextToTokenFeatures>(*this)};
}

std::vector<int32_t> Pipeline::token_ids(const internal::TextSource& text) const {
    const auto length = static_cast<std::size_t>(config_.max_sequence_length);
    if (const auto* value = std::get_if<std::string_view>(&text)) {
        return tokenizer_.encode(*value, length);
    }
    const auto ids = std::get<Span<const int32_t>>(text);
    if (ids.size() == 0 || ids.size() > length) {
        throw std::invalid_argument(
            "SqueezeBERT supplied token IDs exceed the sequence profile or are empty");
    }
    if (std::any_of(ids.begin(), ids.end(),
                    [&](int32_t id) { return id < 0 || id >= config_.vocab_size; })) {
        throw std::invalid_argument("SqueezeBERT supplied token ID outside the model vocabulary");
    }
    return {ids.begin(), ids.end()};
}

std::vector<float> Pipeline::infer(const std::vector<int32_t>& ids, bool pooled) {
    const auto length = config_.max_sequence_length;
    auto padded = ids;
    padded.resize(static_cast<std::size_t>(length), config_.pad_id);
    std::vector<int32_t> mask(static_cast<std::size_t>(length));
    std::fill_n(mask.begin(), ids.size(), 1);

    const std::lock_guard lock(encoder_mutex_);
    const auto outputs = encoder_->forward({
        {"input_ids", {padded.data(), {length}, DType::kInt32}},
        {"attention_mask", {mask.data(), {length}, DType::kInt32}},
    });
    const auto& tensor = outputs.at(pooled ? pooled_output : token_output);
    const std::vector<int64_t> expected_shape =
        pooled ? std::vector<int64_t>{config_.hidden_size}
               : std::vector<int64_t>{length, config_.hidden_size};
    if (tensor.dtype != DType::kFloat32 || tensor.shape != expected_shape || !tensor.data) {
        throw std::runtime_error("invalid SqueezeBERT engine output");
    }
    const auto count = (pooled ? 1 : ids.size()) * static_cast<std::size_t>(config_.hidden_size);
    const auto* begin = static_cast<const float*>(tensor.data);
    if (!std::all_of(begin, begin + count, [](float value) { return std::isfinite(value); })) {
        throw std::runtime_error("SqueezeBERT engine returned nonfinite features");
    }
    return {begin, begin + count};
}

internal::TokenFeaturesResult Pipeline::run(const internal::TextToTokenFeaturesRequest& request,
                                            internal::ConfigView config) {
    require_empty(config);
    const auto ids = token_ids(request.text);
    internal::TokenFeaturesResult result;
    result.features.rows = ids.size();
    result.features.columns = static_cast<uint64_t>(config_.hidden_size);
    result.features.values = infer(ids, false);

    const auto framed = std::holds_alternative<std::string_view>(request.text);
    result.tokens.reserve(ids.size());
    for (std::size_t index = 0; index < ids.size(); ++index) {
        const int32_t source = framed && (index == 0 || index + 1 == ids.size()) ? -1 : 0;
        result.tokens.push_back({ids[index], source, index, false, 0, 0});
    }
    return result;
}

internal::PooledFeaturesResult Pipeline::run(const internal::TextToPooledFeaturesRequest& request,
                                             internal::ConfigView config) {
    require_empty(config);
    return {infer(token_ids(request.text), true), "cls", "none"};
}

} // namespace trtmc::squeezebert
