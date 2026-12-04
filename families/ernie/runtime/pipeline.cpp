/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/ernie/runtime/pipeline.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>

namespace trtmc::ernie {
namespace {

void require_empty_config(internal::ConfigView config) {
    if (!config.empty())
        throw internal::ConfigError("ERNIE feature and embedding tasks accept no runtime config");
}

void validate_engine(const ITrtModule& engine, const RuntimeSettings& settings) {
    if (!engine.ok() || engine.optimization_profile_count() != 1 ||
        engine.input_info().size() != 1 || engine.output_info().size() != 2)
        throw std::invalid_argument("ERNIE bundle contains an invalid TensorRT engine");
    if (!engine.has_input("input_ids") || engine.tensor_dtype("input_ids") != DType::kInt32 ||
        !engine.input_is_dynamic("input_ids") || engine.input_rank("input_ids") != 1)
        throw std::invalid_argument("ERNIE engine input_ids must be dynamic 1D INT32");
    const auto min_shape = engine.input_profile_shape("input_ids", 0, ProfileShapeSelector::kMin);
    const auto max_shape = engine.input_profile_shape("input_ids", 0, ProfileShapeSelector::kMax);
    if (min_shape != std::vector<std::int64_t>{1} ||
        max_shape != std::vector<std::int64_t>{settings.max_sequence_length})
        throw std::invalid_argument("ERNIE engine input_ids profile disagrees with runtime.json");

    if (!engine.has_output("last_hidden_state") ||
        engine.tensor_dtype("last_hidden_state") != DType::kFloat32)
        throw std::invalid_argument("ERNIE engine must expose FP32 last_hidden_state");
    const auto hidden_shape = engine.tensor_shape("last_hidden_state");
    if (hidden_shape.size() != 2 || hidden_shape[1] != settings.hidden_size ||
        (hidden_shape[0] != -1 && hidden_shape[0] != settings.max_sequence_length))
        throw std::invalid_argument("ERNIE engine last_hidden_state shape disagrees with config");

    if (!engine.has_output("pooler_output") ||
        engine.tensor_dtype("pooler_output") != DType::kFloat32 ||
        engine.tensor_shape("pooler_output") != std::vector<std::int64_t>{1, settings.hidden_size})
        throw std::invalid_argument("ERNIE engine must expose FP32 pooler_output [1, hidden]");
}

bool all_finite(const std::vector<float>& values) {
    return std::all_of(values.begin(), values.end(), [](float v) { return std::isfinite(v); });
}

} // namespace

EncoderPipeline::EncoderPipeline(std::unique_ptr<ITrtModule> engine,
                                 std::shared_ptr<const WordPieceTokenizer> tokenizer,
                                 RuntimeSettings settings)
    : engine_(std::move(engine)), tokenizer_(std::move(tokenizer)), settings_(std::move(settings)) {
    if (!engine_ || !tokenizer_)
        throw std::invalid_argument("ERNIE pipeline requires both engine and tokenizer");
    if (settings_.primary_task != internal::ITextToEmbedding::kTask &&
        settings_.primary_task != internal::ITextToPooledFeatures::kTask &&
        settings_.primary_task != internal::ITextToTokenFeatures::kTask)
        throw internal::UnsupportedTask("ERNIE does not support primary task: " +
                                        settings_.primary_task);
    if (settings_.hidden_size <= 0 || settings_.vocab_size <= 0 ||
        settings_.max_sequence_length < 2)
        throw std::invalid_argument("ERNIE runtime.json has invalid dimensions");
    if (settings_.vocab_size != tokenizer_->model_vocab_size() ||
        settings_.cls_token_id != tokenizer_->cls_token_id() ||
        settings_.sep_token_id != tokenizer_->sep_token_id() || settings_.pad_token_id < 0 ||
        settings_.pad_token_id >= settings_.vocab_size)
        throw std::invalid_argument("ERNIE runtime.json disagrees with bundled tokenizer");
    validate_engine(*engine_, settings_);
    hidden_ = static_cast<std::size_t>(settings_.hidden_size);
}

std::vector<internal::TaskInstance> EncoderPipeline::task_bindings() {
    return {
        internal::bind<internal::ITextToEmbedding>(*this),
        internal::bind<internal::ITextToPooledFeatures>(*this),
        internal::bind<internal::ITextToTokenFeatures>(*this),
    };
}

std::vector<std::int32_t> EncoderPipeline::resolve_ids(const internal::TextSource& source,
                                                       bool& framed_from_text) const {
    if (const auto* text = std::get_if<std::string_view>(&source)) {
        framed_from_text = true;
        return tokenizer_->encode(*text, static_cast<std::size_t>(settings_.max_sequence_length));
    }
    framed_from_text = false;
    const auto ids = std::get<Span<const std::int32_t>>(source);
    if (ids.empty() || ids.size() > static_cast<std::size_t>(settings_.max_sequence_length))
        throw std::invalid_argument("ERNIE token count is outside [1, max_sequence_length]");
    for (const auto id : ids) {
        if (id < 0 || id >= settings_.vocab_size)
            throw std::invalid_argument("ERNIE token ID is outside model vocabulary");
    }
    return {ids.begin(), ids.end()};
}

EncoderPipeline::EngineOutput EncoderPipeline::forward(const std::vector<std::int32_t>& ids) {
    if (ids.empty() || ids.size() > static_cast<std::size_t>(settings_.max_sequence_length))
        throw std::invalid_argument("ERNIE input token count is outside engine capacity");
    auto input = ids;
    const auto length = static_cast<std::int64_t>(ids.size());
    TensorMap inputs;
    inputs.emplace("input_ids", Tensor{input.data(), {length}, DType::kInt32});

    std::lock_guard<std::mutex> lock(mutex_);
    const auto outputs = engine_->forward(inputs);

    const auto hidden_it = outputs.find("last_hidden_state");
    const auto pool_it = outputs.find("pooler_output");
    if (hidden_it == outputs.end() || pool_it == outputs.end())
        throw std::runtime_error("ERNIE engine output is missing required tensors");

    const auto& hidden_tensor = hidden_it->second;
    const auto& pool_tensor = pool_it->second;
    if (hidden_tensor.data == nullptr || hidden_tensor.dtype != DType::kFloat32 ||
        hidden_tensor.shape != std::vector<std::int64_t>{length, settings_.hidden_size})
        throw std::runtime_error("ERNIE engine returned invalid last_hidden_state");
    if (pool_tensor.data == nullptr || pool_tensor.dtype != DType::kFloat32 ||
        pool_tensor.shape != std::vector<std::int64_t>{1, settings_.hidden_size})
        throw std::runtime_error("ERNIE engine returned invalid pooler_output");

    EngineOutput result;
    result.last_hidden_state.resize(ids.size() * hidden_);
    std::memcpy(result.last_hidden_state.data(), hidden_tensor.data,
                result.last_hidden_state.size() * sizeof(float));
    result.pooler_output.resize(hidden_);
    std::memcpy(result.pooler_output.data(), pool_tensor.data, hidden_ * sizeof(float));

    if (!all_finite(result.last_hidden_state) || !all_finite(result.pooler_output))
        throw std::runtime_error("ERNIE engine returned non-finite features");
    return result;
}

std::vector<float> EncoderPipeline::mean_pool(const std::vector<float>& states,
                                              std::size_t rows) const {
    if (rows == 0 || states.size() != rows * hidden_)
        throw std::runtime_error("ERNIE mean_pool input shape mismatch");
    std::vector<double> sums(hidden_, 0.0);
    for (std::size_t row = 0; row < rows; ++row) {
        const std::size_t offset = row * hidden_;
        for (std::size_t col = 0; col < hidden_; ++col)
            sums[col] += static_cast<double>(states[offset + col]);
    }
    std::vector<float> mean(hidden_);
    const double inv = 1.0 / static_cast<double>(rows);
    for (std::size_t col = 0; col < hidden_; ++col)
        mean[col] = static_cast<float>(sums[col] * inv);
    if (!all_finite(mean))
        throw std::runtime_error("ERNIE mean_pool produced non-finite values");
    return mean;
}

internal::SemanticEmbeddingResult
EncoderPipeline::run(const internal::TextToEmbeddingRequest& request, internal::ConfigView config) {
    require_empty_config(config);
    switch (request.role) {
    case internal::EmbeddingRole::Default:
    case internal::EmbeddingRole::Query:
    case internal::EmbeddingRole::Document:
        break;
    default:
        throw std::invalid_argument("ERNIE received unknown embedding role");
    }
    const auto ids =
        tokenizer_->encode(request.text, static_cast<std::size_t>(settings_.max_sequence_length));
    const auto out = forward(ids);
    return {mean_pool(out.last_hidden_state, ids.size()), "", "mean", "none"};
}

internal::PooledFeaturesResult
EncoderPipeline::run(const internal::TextToPooledFeaturesRequest& request,
                     internal::ConfigView config) {
    require_empty_config(config);
    bool framed = false;
    const auto ids = resolve_ids(request.text, framed);
    auto out = forward(ids);
    return {std::move(out.pooler_output), "cls", "none"};
}

internal::TokenFeaturesResult
EncoderPipeline::run(const internal::TextToTokenFeaturesRequest& request,
                     internal::ConfigView config) {
    require_empty_config(config);
    bool framed = false;
    const auto ids = resolve_ids(request.text, framed);
    auto out = forward(ids);

    internal::TokenFeaturesResult result;
    result.features = {std::move(out.last_hidden_state), ids.size(), hidden_};
    result.tokens.reserve(ids.size());
    for (std::size_t i = 0; i < ids.size(); ++i) {
        const bool is_inserted = framed && (i == 0 || i + 1 == ids.size());
        result.tokens.push_back({ids[i], is_inserted ? -1 : 0, i, false, 0, 0});
    }
    return result;
}

} // namespace trtmc::ernie
