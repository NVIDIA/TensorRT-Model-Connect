/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/kolors/runtime/pipeline.h"

#include <numeric>
#include <stdexcept>
#include <utility>

namespace trtmc::kolors {

Pipeline::Pipeline(ModuleFactory create_engine, RuntimeConfig config)
    : create_engine_(std::move(create_engine)), config_(config) {
    if (!create_engine_ || config_.hidden_size <= 0 || config_.vocab_size <= 0 ||
        config_.max_sequence_length <= 0)
        throw std::invalid_argument("kolors requires an engine factory and positive dimensions");
}

std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::ITextToTokenFeatures>(*this)};
}

internal::TokenFeaturesResult Pipeline::run(const internal::TextToTokenFeaturesRequest& request,
                                            internal::ConfigView config) {
    if (!config.empty())
        throw internal::ConfigError("kolors has no runtime configuration");
    const auto* source = std::get_if<Span<const std::int32_t>>(&request.text);
    if (!source)
        throw std::invalid_argument("kolors checkpoint has no tokenizer; provide token IDs");
    if (source->empty() || source->data() == nullptr ||
        source->size() > static_cast<std::size_t>(config_.max_sequence_length))
        throw std::invalid_argument("kolors token count is outside the built sequence profile");
    for (const auto id : *source) {
        if (id < 0 || id >= config_.vocab_size)
            throw std::invalid_argument("kolors token ID is outside the checkpoint vocabulary");
    }
    if (!engine_) {
        auto engine = create_engine_();
        if (!engine || !engine->ok())
            throw std::runtime_error("kolors engine failed to load");
        engine_ = std::move(engine);
        create_engine_ = {};
    }
    std::vector<std::int32_t> ids(source->begin(), source->end());
    std::vector<std::int32_t> positions(ids.size());
    std::iota(positions.begin(), positions.end(), 0);
    const auto length = static_cast<std::int64_t>(ids.size());
    Tensor tokens{ids.data(), {1, length}, DType::kInt32};
    Tensor offsets{positions.data(), {1, length}, DType::kInt32};
    const auto output = engine_->forward({{"input_ids", tokens}, {"position_ids", offsets}});
    const auto found = output.find("last_hidden_state");
    const std::vector<std::int64_t> expected{1, length, config_.hidden_size};
    if (found == output.end() || found->second.data == nullptr ||
        found->second.dtype != DType::kFloat32 || found->second.shape != expected)
        throw std::runtime_error("kolors engine returned unusable token features");
    const auto* values = static_cast<const float*>(found->second.data);
    internal::TokenFeaturesResult result;
    result.features.rows = ids.size();
    result.features.columns = static_cast<std::uint64_t>(config_.hidden_size);
    result.features.values.assign(values, values + ids.size() * config_.hidden_size);
    result.tokens.reserve(ids.size());
    for (std::size_t index = 0; index < ids.size(); ++index) {
        internal::FeatureToken token;
        token.token_id = ids[index];
        token.input_index = 0;
        token.token_index = index;
        result.tokens.push_back(token);
    }
    return result;
}

} // namespace trtmc::kolors
