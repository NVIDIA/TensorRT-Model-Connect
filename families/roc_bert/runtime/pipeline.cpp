/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/roc_bert/runtime/pipeline.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>

namespace trtmc::roc_bert {
namespace {

constexpr std::array<const char*, 4> kDynamicInputs{
    "input_ids",
    "input_shape_ids",
    "input_pronunciation_ids",
    "attention_mask",
};

void require_empty_config(internal::ConfigView config) {
    if (!config.empty())
        throw internal::ConfigError("RoCBert tasks accept no runtime configuration");
}

bool all_finite(const float* data, std::size_t count) {
    for (std::size_t i = 0; i < count; ++i) {
        if (!std::isfinite(data[i]))
            return false;
    }
    return true;
}

void validate_engine(const ITrtModule& engine, const RuntimeSettings& settings) {
    if (!engine.ok() || engine.optimization_profile_count() != 1 ||
        engine.input_info().size() != 5 || engine.output_info().size() != 3)
        throw std::invalid_argument("RoCBert bundle contains an invalid TensorRT engine");

    for (const char* name : kDynamicInputs) {
        if (!engine.has_input(name) || engine.tensor_dtype(name) != DType::kInt32 ||
            !engine.input_is_dynamic(name) || engine.input_rank(name) != 1)
            throw std::invalid_argument(std::string("RoCBert engine input ") + name +
                                        " must be dynamic 1D INT32");
        const auto min_shape = engine.input_profile_shape(name, 0, ProfileShapeSelector::kMin);
        const auto max_shape = engine.input_profile_shape(name, 0, ProfileShapeSelector::kMax);
        if (min_shape != std::vector<std::int64_t>{1} ||
            max_shape != std::vector<std::int64_t>{settings.max_sequence_length})
            throw std::invalid_argument(std::string("RoCBert engine input profile for ") + name +
                                        " disagrees with runtime.json");
    }

    if (!engine.has_input("has_aux_ids") || engine.tensor_dtype("has_aux_ids") != DType::kInt32 ||
        engine.input_is_dynamic("has_aux_ids") || engine.input_rank("has_aux_ids") != 1 ||
        engine.tensor_shape("has_aux_ids") != std::vector<std::int64_t>{1}) {
        throw std::invalid_argument("RoCBert engine input has_aux_ids must be static INT32 [1]");
    }

    // TrtModuleImpl resolves output allocation shapes at the kMax profile endpoint
    // ([max_sequence_length, width]); the constructor preflight below also verifies min=1.
    auto check_seq_output = [&](const char* name, std::int32_t expected_cols) {
        if (!engine.has_output(name) || engine.tensor_dtype(name) != DType::kFloat32)
            throw std::invalid_argument(std::string("RoCBert engine must expose FP32 ") + name);
        const auto shape = engine.tensor_shape(name);
        if (shape != std::vector<std::int64_t>{settings.max_sequence_length, expected_cols})
            throw std::invalid_argument(std::string("RoCBert engine ") + name +
                                        " max-profile shape disagrees with runtime.json");
    };
    check_seq_output("prediction_logits", settings.vocab_size);
    check_seq_output("last_hidden_state", settings.hidden_size);

    if (!engine.has_output("pooler_output") ||
        engine.tensor_dtype("pooler_output") != DType::kFloat32 ||
        engine.tensor_shape("pooler_output") != std::vector<std::int64_t>{1, settings.hidden_size})
        throw std::invalid_argument("RoCBert engine must expose FP32 pooler_output [1, hidden]");
}

void validate_triplet(const EncodedTriplet& triplet, const RuntimeSettings& settings) {
    const std::size_t n = triplet.input_ids.size();
    if (n == 0 || n > static_cast<std::size_t>(settings.max_sequence_length))
        throw std::invalid_argument(
            "RoCBert input token count is outside [1, max_sequence_length]");
    if (triplet.input_shape_ids.size() != n || triplet.input_pronunciation_ids.size() != n ||
        triplet.attention_mask.size() != n)
        throw std::invalid_argument("RoCBert multimodal input arrays have mismatched lengths");
    if (triplet.has_aux_ids != 0 && triplet.has_aux_ids != 1)
        throw std::invalid_argument("RoCBert has_aux_ids must be 0 or 1");
    bool any_active = false;
    for (std::size_t i = 0; i < n; ++i) {
        if (triplet.input_ids[i] < 0 || triplet.input_ids[i] >= settings.vocab_size)
            throw std::invalid_argument("RoCBert input_id is outside model vocabulary");
        if (triplet.input_shape_ids[i] < 0 ||
            triplet.input_shape_ids[i] >= settings.shape_vocab_size)
            throw std::invalid_argument("RoCBert input_shape_id is outside shape vocabulary");
        if (triplet.input_pronunciation_ids[i] < 0 ||
            triplet.input_pronunciation_ids[i] >= settings.pronunciation_vocab_size)
            throw std::invalid_argument(
                "RoCBert input_pronunciation_id is outside pronunciation vocabulary");
        if (triplet.attention_mask[i] != 0 && triplet.attention_mask[i] != 1)
            throw std::invalid_argument("RoCBert attention_mask entry must be 0 or 1");
        if (triplet.attention_mask[i] == 1)
            any_active = true;
    }
    if (!any_active)
        throw std::invalid_argument("RoCBert requires at least one non-padding token");
}

const Tensor& require_output_tensor(const TensorMap& outputs, const char* name,
                                    std::int64_t expected_rows, std::int64_t expected_cols) {
    const auto it = outputs.find(name);
    if (it == outputs.end())
        throw std::runtime_error(std::string("RoCBert engine output missing ") + name);
    const auto& tensor = it->second;
    if (tensor.data == nullptr || tensor.dtype != DType::kFloat32 || tensor.shape.size() != 2 ||
        tensor.shape[0] != expected_rows || tensor.shape[1] != expected_cols)
        throw std::runtime_error(std::string("RoCBert engine returned invalid ") + name);
    if (!all_finite(static_cast<const float*>(tensor.data), tensor.numel()))
        throw std::runtime_error(std::string("RoCBert engine returned non-finite ") + name);
    return tensor;
}

std::vector<internal::FeatureToken> build_feature_tokens(const EncodedTriplet& triplet,
                                                         const std::vector<std::size_t>& indices,
                                                         bool framed_from_text) {
    const auto& ids = triplet.input_ids;
    std::vector<internal::FeatureToken> tokens;
    tokens.reserve(indices.size());
    for (const std::size_t idx : indices) {
        const bool is_padding = !framed_from_text && triplet.attention_mask[idx] == 0;
        const bool is_inserted = framed_from_text && (idx == 0 || idx + 1 == ids.size());
        internal::FeatureToken tok;
        tok.token_id = ids[idx];
        tok.input_index = is_padding ? -2 : (is_inserted ? -1 : 0);
        tok.token_index = idx;
        tok.has_byte_offsets = false;
        tok.byte_begin = 0;
        tok.byte_end = 0;
        tokens.push_back(tok);
    }
    return tokens;
}

} // namespace

RoCBertPipeline::RoCBertPipeline(std::unique_ptr<ITrtModule> engine,
                                 std::shared_ptr<const RoCBertTokenizer> tokenizer,
                                 RuntimeSettings settings)
    : engine_(std::move(engine)), tokenizer_(std::move(tokenizer)), settings_(std::move(settings)) {
    if (!engine_ || !tokenizer_)
        throw std::invalid_argument("RoCBert pipeline requires both engine and tokenizer");
    if (settings_.primary_task != internal::IMaskedTextToTokenScores::kTask &&
        settings_.primary_task != internal::ITextToPooledFeatures::kTask &&
        settings_.primary_task != internal::ITextToTokenFeatures::kTask) {
        throw internal::UnsupportedTask("RoCBert does not support primary task: " +
                                        settings_.primary_task);
    }
    if (settings_.hidden_size <= 0 || settings_.vocab_size < 5 || settings_.shape_vocab_size < 1 ||
        settings_.pronunciation_vocab_size < 1 || settings_.max_sequence_length < 3 ||
        settings_.vocabulary_id.empty()) {
        throw std::invalid_argument("RoCBert runtime.json has invalid dimensions");
    }
    if (settings_.vocab_size != tokenizer_->vocab_size() ||
        settings_.shape_vocab_size != tokenizer_->shape_vocab_size() ||
        settings_.pronunciation_vocab_size != tokenizer_->pronunciation_vocab_size() ||
        settings_.pad_token_id != tokenizer_->pad_token_id() ||
        settings_.unk_token_id != tokenizer_->unk_token_id() ||
        settings_.cls_token_id != tokenizer_->cls_token_id() ||
        settings_.sep_token_id != tokenizer_->sep_token_id() ||
        settings_.mask_token_id != tokenizer_->mask_token_id() ||
        settings_.shape_unk_id != tokenizer_->shape_unk_id() ||
        settings_.pronunciation_unk_id != tokenizer_->pronunciation_unk_id()) {
        throw std::invalid_argument("RoCBert runtime.json disagrees with bundled tokenizer");
    }
    validate_engine(*engine_, settings_);
    hidden_ = static_cast<std::size_t>(settings_.hidden_size);
    vocab_ = static_cast<std::size_t>(settings_.vocab_size);

    // Preflight at min profile length (1 token) to reject static [max_sequence_length, width]
    // outputs before exposing any task bindings.
    EncodedTriplet probe;
    probe.has_aux_ids = 1;
    probe.input_ids = {settings_.cls_token_id};
    probe.input_shape_ids = {settings_.shape_unk_id};
    probe.input_pronunciation_ids = {settings_.pronunciation_unk_id};
    probe.attention_mask = {1};
    const auto probe_out = execute_locked(probe);
    (void)require_output_tensor(probe_out, "prediction_logits", 1, settings_.vocab_size);
    (void)require_output_tensor(probe_out, "last_hidden_state", 1, settings_.hidden_size);
    (void)require_output_tensor(probe_out, "pooler_output", 1, settings_.hidden_size);

    EncodedTriplet max_probe;
    const auto max_n = static_cast<std::size_t>(settings_.max_sequence_length);
    max_probe.has_aux_ids = 1;
    max_probe.input_ids.assign(max_n, settings_.cls_token_id);
    max_probe.input_shape_ids.assign(max_n, settings_.shape_unk_id);
    max_probe.input_pronunciation_ids.assign(max_n, settings_.pronunciation_unk_id);
    max_probe.attention_mask.assign(max_n, 1);
    const auto max_probe_out = execute_locked(max_probe);
    (void)require_output_tensor(max_probe_out, "prediction_logits", settings_.max_sequence_length,
                                settings_.vocab_size);
    (void)require_output_tensor(max_probe_out, "last_hidden_state", settings_.max_sequence_length,
                                settings_.hidden_size);
    (void)require_output_tensor(max_probe_out, "pooler_output", 1, settings_.hidden_size);
}

std::vector<internal::TaskInstance> RoCBertPipeline::task_bindings() {
    return {
        internal::bind<internal::IMaskedTextToTokenScores>(*this),
        internal::bind<internal::ITextToPooledFeatures>(*this),
        internal::bind<internal::ITextToTokenFeatures>(*this),
    };
}

EncodedTriplet RoCBertPipeline::resolve_inputs(const internal::TextSource& source,
                                               bool& framed_from_text) const {
    if (const auto* text = std::get_if<std::string_view>(&source)) {
        framed_from_text = true;
        return tokenizer_->encode(*text, static_cast<std::size_t>(settings_.max_sequence_length));
    }
    framed_from_text = false;
    const auto ids = std::get<Span<const std::int32_t>>(source);
    if (ids.empty() || ids.size() > static_cast<std::size_t>(settings_.max_sequence_length))
        throw std::invalid_argument("RoCBert token count is outside [1, max_sequence_length]");

    EncodedTriplet triplet;
    triplet.has_aux_ids = 0;
    triplet.input_ids.assign(ids.begin(), ids.end());
    triplet.input_shape_ids.assign(ids.size(), 0);
    triplet.input_pronunciation_ids.assign(ids.size(), 0);
    triplet.attention_mask.resize(ids.size());
    bool any_non_pad = false;
    for (std::size_t i = 0; i < ids.size(); ++i) {
        const auto id = ids[i];
        if (id < 0 || id >= settings_.vocab_size)
            throw std::invalid_argument("RoCBert token ID is outside model vocabulary");
        const bool active = id != settings_.pad_token_id;
        triplet.attention_mask[i] = active ? 1 : 0;
        if (active)
            any_non_pad = true;
    }
    if (!any_non_pad)
        throw std::invalid_argument("RoCBert requires at least one non-padding token ID");
    return triplet;
}

TensorMap RoCBertPipeline::execute_locked(EncodedTriplet& triplet) {
    if (failed_)
        throw std::runtime_error("RoCBert engine is unavailable after an earlier failed execution");
    const auto length = static_cast<std::int64_t>(triplet.input_ids.size());
    active_has_aux_ = triplet.has_aux_ids;
    const TensorMap inputs{
        {"input_ids", Tensor{triplet.input_ids.data(), {length}, DType::kInt32}},
        {"input_shape_ids", Tensor{triplet.input_shape_ids.data(), {length}, DType::kInt32}},
        {"input_pronunciation_ids",
         Tensor{triplet.input_pronunciation_ids.data(), {length}, DType::kInt32}},
        {"attention_mask", Tensor{triplet.attention_mask.data(), {length}, DType::kInt32}},
        {"has_aux_ids", Tensor{&active_has_aux_, {1}, DType::kInt32}},
    };
    try {
        return engine_->forward(inputs);
    } catch (...) {
        try {
            engine_->sync();
            if (!engine_->ok())
                failed_ = true;
        } catch (...) {
            failed_ = true;
            failed_triplet_ = std::move(triplet);
        }
        throw;
    }
}

std::vector<float>
RoCBertPipeline::forward_masked_rows(EncodedTriplet& triplet,
                                     const std::vector<std::size_t>& selected_rows) {
    validate_triplet(triplet, settings_);
    const auto length = static_cast<std::int64_t>(triplet.input_ids.size());
    const std::size_t seq_count = triplet.input_ids.size();

    std::lock_guard<std::mutex> lock(mutex_);
    const auto outputs = execute_locked(triplet);
    const auto& logits =
        require_output_tensor(outputs, "prediction_logits", length, settings_.vocab_size);
    (void)require_output_tensor(outputs, "last_hidden_state", length, settings_.hidden_size);
    (void)require_output_tensor(outputs, "pooler_output", 1, settings_.hidden_size);

    const auto* src = static_cast<const float*>(logits.data);
    std::vector<float> selected;
    selected.reserve(selected_rows.size() * vocab_);
    for (const std::size_t row : selected_rows) {
        if (row >= seq_count)
            throw std::out_of_range("RoCBert selected row index out of range");
        selected.insert(selected.end(), src + row * vocab_, src + (row + 1) * vocab_);
    }
    return selected;
}

std::vector<float> RoCBertPipeline::forward_pooled(EncodedTriplet& triplet) {
    validate_triplet(triplet, settings_);
    const auto length = static_cast<std::int64_t>(triplet.input_ids.size());

    std::lock_guard<std::mutex> lock(mutex_);
    const auto outputs = execute_locked(triplet);
    (void)require_output_tensor(outputs, "prediction_logits", length, settings_.vocab_size);
    (void)require_output_tensor(outputs, "last_hidden_state", length, settings_.hidden_size);
    const auto& pooled = require_output_tensor(outputs, "pooler_output", 1, settings_.hidden_size);

    std::vector<float> values(hidden_);
    std::memcpy(values.data(), pooled.data, hidden_ * sizeof(float));
    return values;
}

std::vector<float> RoCBertPipeline::forward_tokens(EncodedTriplet& triplet) {
    validate_triplet(triplet, settings_);
    const auto length = static_cast<std::int64_t>(triplet.input_ids.size());
    const std::size_t seq_count = triplet.input_ids.size();

    std::lock_guard<std::mutex> lock(mutex_);
    const auto outputs = execute_locked(triplet);
    (void)require_output_tensor(outputs, "prediction_logits", length, settings_.vocab_size);
    const auto& hidden =
        require_output_tensor(outputs, "last_hidden_state", length, settings_.hidden_size);
    (void)require_output_tensor(outputs, "pooler_output", 1, settings_.hidden_size);

    std::vector<float> values(seq_count * hidden_);
    std::memcpy(values.data(), hidden.data, values.size() * sizeof(float));
    return values;
}

internal::VocabularyScoresResult
RoCBertPipeline::run(const internal::MaskedTextToTokenScoresRequest& request,
                     internal::ConfigView config) {
    require_empty_config(config);
    bool framed = false;
    auto triplet = resolve_inputs(request.text, framed);

    std::vector<std::size_t> selected;
    std::vector<std::size_t> active_rows;
    for (std::size_t i = 0; i < triplet.input_ids.size(); ++i) {
        if (triplet.attention_mask[i] != 0) {
            active_rows.push_back(i);
            if (triplet.input_ids[i] == settings_.mask_token_id)
                selected.push_back(i);
        }
    }
    if (selected.empty())
        selected = std::move(active_rows);

    auto values = forward_masked_rows(triplet, selected);
    internal::VocabularyScoresResult result;
    result.vocabulary_id = settings_.vocabulary_id;
    result.logits = {std::move(values), selected.size(), vocab_};
    result.positions = build_feature_tokens(triplet, selected, framed);
    return result;
}

internal::PooledFeaturesResult
RoCBertPipeline::run(const internal::TextToPooledFeaturesRequest& request,
                     internal::ConfigView config) {
    require_empty_config(config);
    bool framed = false;
    auto triplet = resolve_inputs(request.text, framed);
    return {forward_pooled(triplet), "cls", "none"};
}

internal::TokenFeaturesResult
RoCBertPipeline::run(const internal::TextToTokenFeaturesRequest& request,
                     internal::ConfigView config) {
    require_empty_config(config);
    bool framed = false;
    auto triplet = resolve_inputs(request.text, framed);
    const std::size_t count = triplet.input_ids.size();
    std::vector<std::size_t> all_indices(count);
    for (std::size_t i = 0; i < count; ++i)
        all_indices[i] = i;

    auto features = forward_tokens(triplet);
    internal::TokenFeaturesResult result;
    result.features = {std::move(features), count, hidden_};
    result.tokens = build_feature_tokens(triplet, all_indices, framed);
    return result;
}

} // namespace trtmc::roc_bert
