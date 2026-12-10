/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/ibert/runtime/pipeline.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace trtmc::ibert {
namespace {

using Task = internal::IMaskedTextToTokenScores;

void validate_engine(const ITrtModule& engine, const RuntimeConfig& config) {
    if (!engine.ok() || engine.input_info().size() != 3 || engine.output_info().size() != 1) {
        throw std::runtime_error("I-BERT engine has unexpected I/O count or invalid state");
    }
    const std::vector<std::int64_t> input_shape{config.sequence_length};
    for (const char* name : {"input_ids", "position_ids", "attention_mask"}) {
        if (!engine.has_input(name) || engine.tensor_dtype(name) != DType::kInt32 ||
            engine.tensor_shape(name) != input_shape) {
            throw std::runtime_error(std::string("I-BERT engine has invalid input tensor: ") +
                                     name);
        }
    }
    const std::vector<std::int64_t> expected_out{config.sequence_length, config.vocab_size};
    if (!engine.has_output("logits") || engine.tensor_dtype("logits") != DType::kFloat32 ||
        engine.tensor_shape("logits") != expected_out) {
        throw std::runtime_error("I-BERT engine has invalid output tensor: logits");
    }
}

void fill_position_ids(const std::vector<std::int32_t>& input_ids, const RuntimeConfig& config,
                       std::vector<std::int32_t>& position_ids) {
    // Matches IBertEmbeddings.create_position_ids_from_input_ids(input_ids, pad_token_id).
    std::int64_t non_pad_count = 0;
    for (std::size_t i = 0; i < input_ids.size(); ++i) {
        if (input_ids[i] != config.pad_token_id) {
            ++non_pad_count;
            const std::int64_t pos = non_pad_count + static_cast<std::int64_t>(config.pad_token_id);
            if (pos >= static_cast<std::int64_t>(config.max_position_embeddings)) {
                throw std::invalid_argument(
                    "I-BERT non-padding token count exceeds max_position_embeddings capacity");
            }
            position_ids[i] = static_cast<std::int32_t>(pos);
        } else {
            position_ids[i] = config.pad_token_id;
        }
    }
}

} // namespace

IBertPipeline::IBertPipeline(std::unique_ptr<ITrtModule> encoder,
                             std::shared_ptr<const ByteLevelBpeTokenizer> tokenizer,
                             RuntimeConfig config)
    : encoder_(std::move(encoder)), tokenizer_(std::move(tokenizer)), config_(std::move(config)) {
    if (!encoder_) {
        throw std::runtime_error("I-BERT pipeline requires a valid TensorRT engine");
    }
    if (!tokenizer_) {
        throw std::runtime_error("I-BERT pipeline requires a valid tokenizer");
    }
    validate_engine(*encoder_, config_);
}

const char* IBertPipeline::task() const noexcept {
    return Task::kTask.data();
}

std::vector<internal::TaskInstance> IBertPipeline::task_bindings() {
    return {internal::bind<Task>(*this)};
}

std::vector<std::int64_t> IBertPipeline::output_shape() const {
    return {config_.sequence_length, config_.vocab_size};
}

internal::VocabularyScoresResult
IBertPipeline::run(const internal::MaskedTextToTokenScoresRequest& request,
                   internal::ConfigView options) {
    if (!options.empty()) {
        throw internal::ConfigError("I-BERT has no runtime configuration fields");
    }

    const auto window = static_cast<std::size_t>(config_.sequence_length);
    const bool framed_here = std::holds_alternative<std::string_view>(request.text);
    std::vector<std::int32_t> tokens;
    if (framed_here) {
        const auto text = std::get<std::string_view>(request.text);
        const auto max_body = window - 2;
        const auto body = tokenizer_->encode_body(text, max_body);
        if (body.size() > max_body) {
            throw std::invalid_argument("I-BERT input exceeds engine sequence length of " +
                                        std::to_string(window) + " tokens");
        }
        tokens.reserve(body.size() + 2);
        tokens.push_back(config_.bos_token_id);
        tokens.insert(tokens.end(), body.begin(), body.end());
        tokens.push_back(config_.eos_token_id);
    } else {
        const auto& caller_ids = std::get<Span<const std::int32_t>>(request.text);
        if (caller_ids.size() == 0) {
            throw std::invalid_argument("I-BERT requires at least one token ID");
        }
        if (caller_ids.size() > window) {
            throw std::invalid_argument("I-BERT token IDs exceed engine sequence length of " +
                                        std::to_string(window));
        }
        tokens.reserve(caller_ids.size());
        for (const std::int32_t id : caller_ids) {
            if (id < 0 || id >= config_.vocab_size) {
                throw std::invalid_argument("I-BERT token ID is outside the vocabulary");
            }
            tokens.push_back(id);
        }
    }

    std::vector<std::size_t> selected;
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        if (tokens[i] == config_.mask_token_id) {
            selected.push_back(i);
        }
    }
    if (selected.empty()) {
        selected.reserve(tokens.size());
        for (std::size_t i = 0; i < tokens.size(); ++i) {
            selected.push_back(i);
        }
    }

    std::vector<std::int32_t> input_ids(window, config_.pad_token_id);
    std::vector<std::int32_t> position_ids(window, config_.pad_token_id);
    std::vector<std::int32_t> attention_mask(window, 0);
    std::copy(tokens.begin(), tokens.end(), input_ids.begin());
    std::fill_n(attention_mask.begin(), tokens.size(), 1);
    fill_position_ids(input_ids, config_, position_ids);

    const std::lock_guard lock(mutex_);
    if (failed_) {
        throw std::runtime_error("I-BERT engine is unavailable after a failed execution");
    }

    const TensorMap inputs{
        {"input_ids", {input_ids.data(), {config_.sequence_length}, DType::kInt32}},
        {"position_ids", {position_ids.data(), {config_.sequence_length}, DType::kInt32}},
        {"attention_mask", {attention_mask.data(), {config_.sequence_length}, DType::kInt32}},
    };
    TensorMap outputs;
    try {
        outputs = encoder_->forward(inputs);
    } catch (...) {
        failed_ = true;
        try {
            encoder_->sync();
        } catch (...) {
            // Preserve upload buffers until module teardown if device sync also fails.
            failed_input_ids_.swap(input_ids);
            failed_position_ids_.swap(position_ids);
            failed_attention_mask_.swap(attention_mask);
        }
        throw;
    }

    const auto out_it = outputs.find("logits");
    if (out_it == outputs.end()) {
        throw std::runtime_error("I-BERT engine output is missing 'logits'");
    }
    const auto& logits = out_it->second;
    if (logits.dtype != DType::kFloat32 || logits.shape != output_shape() ||
        logits.data == nullptr) {
        throw std::runtime_error("I-BERT engine returned invalid 'logits' tensor");
    }

    const auto vocab = static_cast<std::size_t>(config_.vocab_size);
    internal::VocabularyScoresResult result;
    result.vocabulary_id = config_.vocabulary_id;
    result.logits.rows = selected.size();
    result.logits.columns = static_cast<std::uint64_t>(vocab);
    result.logits.values.reserve(selected.size() * vocab);
    result.positions.reserve(selected.size());

    const auto* scores = static_cast<const float*>(logits.data);
    for (const std::size_t index : selected) {
        const float* row_begin = scores + index * vocab;
        const float* row_end = row_begin + vocab;
        if (!std::all_of(row_begin, row_end, [](float v) { return std::isfinite(v); })) {
            throw std::runtime_error("I-BERT engine returned non-finite logits");
        }
        result.logits.values.insert(result.logits.values.end(), row_begin, row_end);
        internal::FeatureToken token{};
        token.token_id = tokens[index];
        token.token_index = index;
        const bool inserted = framed_here && (index == 0 || index + 1 == tokens.size());
        token.input_index = inserted ? -1 : 0;
        result.positions.push_back(token);
    }
    return result;
}

} // namespace trtmc::ibert
