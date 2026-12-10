/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/perceiver/runtime/pipeline.h"

#include <numeric>
#include <stdexcept>
#include <utility>

namespace trtmc::perceiver {

Pipeline::Pipeline(std::unique_ptr<ITrtModule> engine, RuntimeConfig config)
    : engine_(std::move(engine)), config_(config) {
    if (!engine_ || !engine_->ok() || config_.hidden_size <= 0 || config_.vocab_size <= 0 ||
        config_.max_sequence_length <= 0 || config_.mask_index < 0 ||
        config_.mask_index >= config_.vocab_size || config_.vocabulary_id.empty())
        throw std::invalid_argument("perceiver requires a valid engine and positive dimensions");
}

std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::IMaskedTextToTokenScores>(*this)};
}

internal::VocabularyScoresResult
Pipeline::run(const internal::MaskedTextToTokenScoresRequest& request,
              internal::ConfigView config) {
    if (!config.empty())
        throw internal::ConfigError("perceiver has no runtime configuration");
    const auto* source = std::get_if<Span<const std::int32_t>>(&request.text);
    if (!source)
        throw std::invalid_argument("perceiver masked-token runtime requires pretokenized IDs");
    if (source->empty() || source->data() == nullptr ||
        source->size() > static_cast<std::size_t>(config_.max_sequence_length))
        throw std::invalid_argument("perceiver token count is outside the built sequence profile");
    for (const auto id : *source) {
        if (id < 0 || id >= config_.vocab_size)
            throw std::invalid_argument("perceiver token ID is outside the checkpoint vocabulary");
    }
    std::vector<std::int32_t> ids(source->begin(), source->end());
    std::vector<std::size_t> selected;
    for (std::size_t index = 0; index < ids.size(); ++index) {
        if (ids[index] == config_.mask_index)
            selected.push_back(index);
    }
    if (selected.empty())
        throw std::invalid_argument("perceiver input must contain a checkpoint mask_index token");
    std::vector<std::int32_t> positions(ids.size());
    std::iota(positions.begin(), positions.end(), 0);
    const auto length = static_cast<std::int64_t>(ids.size());
    Tensor tokens{ids.data(), {1, length}, DType::kInt32};
    Tensor offsets{positions.data(), {1, length}, DType::kInt32};
    std::vector<std::int32_t> query_positions(selected.begin(), selected.end());
    Tensor queries{
        query_positions.data(), {1, static_cast<std::int64_t>(selected.size())}, DType::kInt32};
    const auto output = engine_->forward(
        {{"input_ids", tokens}, {"position_ids", offsets}, {"decode_positions", queries}});
    const auto found = output.find("logits");
    const std::vector<std::int64_t> expected{1, static_cast<std::int64_t>(selected.size()),
                                             config_.vocab_size};
    if (found == output.end() || found->second.data == nullptr ||
        found->second.dtype != DType::kFloat32 || found->second.shape != expected)
        throw std::runtime_error("perceiver engine returned unusable vocabulary scores");
    const auto* values = static_cast<const float*>(found->second.data);
    internal::VocabularyScoresResult result;
    result.vocabulary_id = config_.vocabulary_id;
    result.logits.rows = selected.size();
    result.logits.columns = static_cast<std::uint64_t>(config_.vocab_size);
    result.logits.values.reserve(selected.size() * config_.vocab_size);
    result.positions.reserve(selected.size());
    for (std::size_t slot = 0; slot < selected.size(); ++slot) {
        const auto index = selected[slot];
        const auto* row = values + slot * config_.vocab_size;
        result.logits.values.insert(result.logits.values.end(), row, row + config_.vocab_size);
        internal::FeatureToken token;
        token.token_id = ids[index];
        token.input_index = 0;
        token.token_index = index;
        result.positions.push_back(token);
    }
    return result;
}

} // namespace trtmc::perceiver
