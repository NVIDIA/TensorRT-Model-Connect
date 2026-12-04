/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/eurobert/runtime/pipeline.h"

#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>

namespace trtmc::eurobert {
namespace {

constexpr const char* kInput = "input_ids";
constexpr const char* kOutput = "logits";

} // namespace

TokenClassifier::TokenClassifier(std::unique_ptr<ITrtModule> engine, Encoder encode,
                                 RuntimeConfig config)
    : engine_(std::move(engine)), encode_(std::move(encode)), config_(config) {
    if (!engine_ || !engine_->ok() || !encode_)
        throw std::invalid_argument("eurobert requires an engine and a tokenizer");
    if (config_.vocab_size <= 0 || config_.max_sequence_length <= 0 || config_.num_labels <= 0)
        throw std::invalid_argument("eurobert runtime bounds must be positive");
    if (!engine_->input_is_dynamic(kInput) || engine_->tensor_dtype(kInput) != DType::kInt32)
        throw std::invalid_argument("eurobert requires a dynamic int32 input_ids");
    const auto profile = engine_->profile_idx();
    const auto minimum = engine_->input_profile_shape(kInput, profile, ProfileShapeSelector::kMin);
    const auto maximum = engine_->input_profile_shape(kInput, profile, ProfileShapeSelector::kMax);
    if (minimum.size() != 1 || minimum[0] != 1 || maximum.size() != 1 ||
        maximum[0] < config_.max_sequence_length)
        throw std::invalid_argument("eurobert engine profile does not cover the bundle range");
    const auto shape = engine_->tensor_shape(kOutput);
    if (shape.size() != 2 || shape[1] != config_.num_labels ||
        engine_->tensor_dtype(kOutput) != DType::kFloat32)
        throw std::invalid_argument("eurobert requires FP32 logits [tokens, labels]");
}

std::vector<internal::TaskInstance> TokenClassifier::task_bindings() {
    return {internal::bind<internal::ITextToHeadScores>(*this)};
}

void TokenClassifier::validate_length(std::size_t length) const {
    if (length == 0)
        throw std::invalid_argument("eurobert input has no tokens");
    if (length > static_cast<std::uint64_t>(config_.max_sequence_length))
        throw std::invalid_argument("eurobert input has " + std::to_string(length) +
                                    " tokens; this bundle accepts at most " +
                                    std::to_string(config_.max_sequence_length));
}

std::vector<std::int32_t> TokenClassifier::resolve_ids(const internal::TextSource& source) const {
    std::vector<std::int32_t> ids;
    if (const auto* text = std::get_if<std::string_view>(&source)) {
        ids = encode_(*text);
        validate_length(ids.size());
    } else {
        const auto given = std::get<Span<const std::int32_t>>(source);
        validate_length(given.size());
        if (!given.data())
            throw std::invalid_argument("eurobert requires storage for explicit token IDs");
        ids.assign(given.begin(), given.end());
    }
    for (const auto id : ids)
        if (id < 0 || id >= config_.vocab_size)
            throw std::invalid_argument("eurobert token ID is outside the vocabulary");
    return ids;
}

internal::HeadScoresResult TokenClassifier::run(const internal::TextToHeadScoresRequest& request,
                                                internal::ConfigView config) {
    if (!config.empty())
        throw internal::ConfigError("eurobert exposes no runtime configuration");
    auto ids = resolve_ids(request.text);
    const auto length = static_cast<std::int64_t>(ids.size());
    const auto outputs = engine_->forward({{kInput, {ids.data(), {length}, DType::kInt32}}});
    const auto found = outputs.find(kOutput);
    if (found == outputs.end())
        throw std::runtime_error("eurobert engine returned no logits");
    const auto& logits = found->second;
    if (logits.data == nullptr || logits.dtype != DType::kFloat32 ||
        logits.shape != std::vector<std::int64_t>{length, config_.num_labels})
        throw std::runtime_error("eurobert engine returned invalid logits");
    std::vector<float> values(logits.numel());
    std::memcpy(values.data(), logits.data, values.size() * sizeof(float));
    return {std::move(values),
            {static_cast<std::uint64_t>(length), static_cast<std::uint64_t>(config_.num_labels)},
            internal::ScoreKind::Logit,
            "none",
            "none"};
}

} // namespace trtmc::eurobert
