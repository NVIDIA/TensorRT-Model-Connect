/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/funnel/runtime/pipeline.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace trtmc::funnel {

Pipeline::Pipeline(std::unique_ptr<ITrtModule> engine, RuntimeConfig config)
    : engine_(std::move(engine)), config_(config) {
    if (!engine_ || !engine_->ok() || config_.hidden_size <= 0 || config_.vocab_size <= 0 ||
        config_.max_sequence_length < 8 || config_.max_sequence_length % 4 != 0 ||
        config_.pad_token_id < 0 || config_.pad_token_id >= config_.vocab_size)
        throw std::invalid_argument("funnel requires a valid engine and positive dimensions");
}

std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::ITextToTokenFeatures>(*this)};
}

internal::TokenFeaturesResult Pipeline::run(const internal::TextToTokenFeaturesRequest& request,
                                            internal::ConfigView config) {
    if (!config.empty())
        throw internal::ConfigError("funnel has no runtime configuration");
    const auto* source = std::get_if<Span<const std::int32_t>>(&request.text);
    if (!source)
        throw std::invalid_argument("funnel token-feature runtime requires pretokenized IDs");
    if (source->empty() || source->data() == nullptr ||
        source->size() > static_cast<std::size_t>(config_.max_sequence_length))
        throw std::invalid_argument("funnel token count is outside the built sequence profile");
    for (const auto id : *source) {
        if (id < 0 || id >= config_.vocab_size)
            throw std::invalid_argument("funnel token ID is outside the checkpoint vocabulary");
    }
    std::vector<std::int32_t> ids(source->begin(), source->end());
    const auto length = static_cast<std::int64_t>(ids.size());
    ids.resize(static_cast<std::size_t>(config_.max_sequence_length), config_.pad_token_id);
    std::vector<float> mask(ids.size(), 0.0F);
    std::fill_n(mask.begin(), static_cast<std::size_t>(length), 1.0F);
    Tensor tokens{ids.data(), {1, config_.max_sequence_length}, DType::kInt32};
    Tensor validity{mask.data(), {1, config_.max_sequence_length}, DType::kFloat32};
    const auto output = engine_->forward({{"input_ids", tokens}, {"attention_mask", validity}});
    const auto found = output.find("last_hidden_state");
    const std::vector<std::int64_t> expected{1, config_.max_sequence_length, config_.hidden_size};
    if (found == output.end() || found->second.data == nullptr ||
        found->second.dtype != DType::kFloat32 || found->second.shape != expected)
        throw std::runtime_error("funnel engine returned unusable token features");
    const auto* values = static_cast<const float*>(found->second.data);
    internal::TokenFeaturesResult result;
    result.features.rows = static_cast<std::uint64_t>(length);
    result.features.columns = static_cast<std::uint64_t>(config_.hidden_size);
    result.features.values.assign(values, values + length * config_.hidden_size);
    result.tokens.reserve(static_cast<std::size_t>(length));
    for (std::size_t index = 0; index < static_cast<std::size_t>(length); ++index) {
        internal::FeatureToken token;
        token.token_id = ids[index];
        token.input_index = 0;
        token.token_index = index;
        result.tokens.push_back(token);
    }
    return result;
}

} // namespace trtmc::funnel
