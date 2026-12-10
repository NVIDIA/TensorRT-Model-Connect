/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/roformer/runtime/pipeline.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <variant>

namespace trtmc::roformer {

RoFormerPipeline::RoFormerPipeline(std::unique_ptr<ITrtModule> encoder,
                                   std::unique_ptr<SmilesSpeTokenizer> tokenizer,
                                   RuntimeConfig config)
    : encoder_(std::move(encoder)), tokenizer_(std::move(tokenizer)), config_(std::move(config)) {
    if (!encoder_ || !encoder_->ok())
        throw std::runtime_error("Invalid RoFormer TensorRT module");
    if (!tokenizer_ || static_cast<std::int32_t>(tokenizer_->vocab_size()) != config_.vocab_size)
        throw std::runtime_error("Invalid RoFormer tokenizer");
    if (encoder_->input_info().size() != 2 || encoder_->output_info().size() != 1)
        throw std::runtime_error("Unexpected RoFormer engine I/O count");

    const std::vector<std::int64_t> input_shape{config_.sequence_length};
    for (const auto* name : {"input_ids", "attention_mask"}) {
        if (!encoder_->has_input(name) || encoder_->tensor_dtype(name) != DType::kInt32 ||
            encoder_->tensor_shape(name) != input_shape) {
            throw std::runtime_error(std::string("Invalid RoFormer engine input: ") + name);
        }
    }
    if (!encoder_->has_output("logits") || encoder_->tensor_dtype("logits") != DType::kFloat32 ||
        encoder_->tensor_shape("logits") != output_shape()) {
        throw std::runtime_error("Invalid RoFormer engine output: logits");
    }
}

std::vector<internal::TaskInstance> RoFormerPipeline::task_bindings() {
    return {internal::bind<internal::IMaskedTextToTokenScores>(*this)};
}

std::pair<std::vector<std::int32_t>, std::size_t>
RoFormerPipeline::prepare_inputs(const internal::TextSource& source) const {
    const auto limit = static_cast<std::size_t>(config_.sequence_length);
    if (const auto* span = std::get_if<Span<const std::int32_t>>(&source)) {
        if (span->size() == 0 || span->size() > limit)
            throw std::invalid_argument("RoFormer token IDs are empty or exceed sequence_length");
        std::vector<std::int32_t> padded(limit, config_.pad_token_id);
        for (std::size_t i = 0; i < span->size(); ++i) {
            const auto id = (*span)[i];
            if (id < 0 || id >= config_.vocab_size)
                throw std::invalid_argument("RoFormer token ID is outside vocabulary range");
            padded[i] = id;
        }
        return {std::move(padded), 0U};
    }

    const auto text = std::get<std::string_view>(source);
    auto encoded = tokenizer_->encode_framed(text, limit);
    const std::size_t framed_len = encoded.size();
    encoded.resize(limit, config_.pad_token_id);
    return {std::move(encoded), framed_len};
}

internal::VocabularyScoresResult
RoFormerPipeline::run(const internal::MaskedTextToTokenScoresRequest& request,
                      internal::ConfigView options) {
    if (!options.empty())
        throw internal::ConfigError("RoFormer has no runtime configuration fields");

    auto [input, framed_len] = prepare_inputs(request.text);
    const auto limit = static_cast<std::size_t>(config_.sequence_length);
    std::vector<std::int32_t> attention(limit, 0);
    std::vector<std::size_t> selected;
    std::vector<std::size_t> non_padding;
    for (std::size_t index = 0; index < limit; ++index) {
        const auto id = input[index];
        if (id != config_.pad_token_id) {
            attention[index] = 1;
            non_padding.push_back(index);
            if (id == config_.mask_token_id)
                selected.push_back(index);
        }
    }
    if (non_padding.empty())
        throw std::invalid_argument("RoFormer requires at least one non-padding token");
    if (selected.empty())
        selected = std::move(non_padding);

    const auto vocab = static_cast<std::size_t>(config_.vocab_size);
    internal::VocabularyScoresResult result;
    result.vocabulary_id = config_.vocabulary_id;
    result.logits.rows = static_cast<std::uint64_t>(selected.size());
    result.logits.columns = static_cast<std::uint64_t>(vocab);
    result.logits.values.reserve(selected.size() * vocab);
    result.positions.reserve(selected.size());

    {
        const std::lock_guard<std::mutex> lock(mutex_);
        if (failed_)
            throw std::runtime_error("RoFormer engine is unavailable after a failed execution");

        const TensorMap inputs{
            {"input_ids", {input.data(), {config_.sequence_length}, DType::kInt32}},
            {"attention_mask", {attention.data(), {config_.sequence_length}, DType::kInt32}},
        };
        TensorMap outputs;
        try {
            outputs = encoder_->forward(inputs);
        } catch (...) {
            failed_ = true;
            try {
                encoder_->sync();
            } catch (...) {
                failed_input_.swap(input);
                failed_attention_.swap(attention);
            }
            throw;
        }

        const auto found = outputs.find("logits");
        if (found == outputs.end() || found->second.data == nullptr ||
            found->second.dtype != DType::kFloat32 || found->second.shape != output_shape() ||
            found->second.numel() != limit * vocab) {
            throw std::runtime_error("RoFormer engine returned invalid logits");
        }

        const auto* scores = static_cast<const float*>(found->second.data);
        for (const auto index : selected) {
            const auto* begin = scores + index * vocab;
            const auto* end = begin + vocab;
            if (!std::all_of(begin, end, [](float value) { return std::isfinite(value); }))
                throw std::runtime_error("RoFormer engine returned non-finite logits");
            result.logits.values.insert(result.logits.values.end(), begin, end);
            internal::FeatureToken token{};
            token.token_id = input[index];
            token.input_index =
                (framed_len >= 2U && (index == 0U || index + 1U == framed_len)) ? -1 : 0;
            token.token_index = static_cast<std::uint64_t>(index);
            token.has_byte_offsets = false;
            result.positions.push_back(token);
        }
    }
    return result;
}

} // namespace trtmc::roformer
