/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/colultravbert/runtime/pipeline.h"

#include "families/colultravbert/runtime/image_preprocess.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
namespace trtmc::colultravbert {
namespace {
constexpr size_t kMaxQueryBytes = 8192;

std::vector<float> output(const TensorMap& values, const char* name, size_t count) {
    auto it = values.find(name);
    if (it == values.end() || !it->second.data || it->second.dtype != DType::kFloat32 ||
        it->second.numel() != count)
        throw std::runtime_error("colultravbert invalid component output");
    const auto* p = static_cast<const float*>(it->second.data);
    std::vector<float> result(p, p + count);
    for (float v : result)
        if (!std::isfinite(v))
            throw std::runtime_error("colultravbert nonfinite component output");
    return result;
}
} // namespace
std::vector<int32_t> query_tokens(const ITokenizer& tokenizer, const RuntimeConfig& config,
                                  std::string_view query) {
    if (query.size() > kMaxQueryBytes)
        throw std::invalid_argument("colultravbert query exceeds the 8192-byte input limit");
    for (unsigned char c : query)
        if (c > 127)
            throw std::invalid_argument("colultravbert currently accepts ASCII queries");
    if (query.find("<image>") != std::string_view::npos)
        throw std::invalid_argument("colultravbert query cannot contain image placeholders");
    auto ids = tokenizer.encode(config.query_prefix + std::string(query) + config.query_suffix);
    if (ids.empty() || ids.size() > static_cast<size_t>(config.max_query_length))
        throw std::invalid_argument("colultravbert query exceeds the 512-token prefix profile");
    return ids;
}
float maxsim(const std::vector<float>& query, const std::vector<float>& document) {
    if (query.empty() || document.empty() || query.size() % 768 || document.size() % 768)
        throw std::invalid_argument("colultravbert invalid MaxSim matrix geometry");
    double score = 0;
    for (size_t q = 0; q < query.size(); q += 768) {
        float best = -std::numeric_limits<float>::infinity();
        for (size_t d = 0; d < document.size(); d += 768) {
            float dot = 0;
            for (size_t k = 0; k < 768; ++k)
                dot += query[q + k] * document[d + k];
            best = std::max(best, dot);
        }
        score += best;
    }
    return static_cast<float>(score);
}
Pipeline::Pipeline(std::unique_ptr<ITrtModule> vision, std::unique_ptr<ITrtModule> embedding,
                   std::unique_ptr<ITokenizer> tokenizer, RuntimeConfig config)
    : vision_(std::move(vision)), embedding_(std::move(embedding)),
      tokenizer_(std::move(tokenizer)), config_(std::move(config)) {
    if (!vision_ || !embedding_ || !vision_->ok() || !embedding_->ok() || !tokenizer_ ||
        config_.document_tokens != 1734 || config_.document_ids.size() != 1734 ||
        config_.max_query_length != 512)
        throw std::invalid_argument(
            "colultravbert requires both published components and their profiles");
}
std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::ITextImageToRelevance>(*this)};
}
std::vector<float> Pipeline::embed(std::vector<int32_t>& ids, std::vector<float>& images) {
    return output(
        embedding_->forward(
            {{"input_ids", {ids.data(), {1, static_cast<int64_t>(ids.size())}, DType::kInt32}},
             {"image_features", {images.data(), {1, 1664, 768}, DType::kFloat32}}}),
        "features", ids.size() * 768);
}
internal::RelevanceResult Pipeline::run(const internal::TextImageToRelevanceRequest& request,
                                        internal::ConfigView supplied) {
    internal::validate_config({}, supplied);
    auto ids = query_tokens(*tokenizer_, config_, request.query);
    auto pixels = prepare_document(request.document);
    std::vector<float> images(1664 * 768, 0);
    const auto query = embed(ids, images);
    images = output(
        vision_->forward({{"pixel_values", {pixels.data(), {26, 3, 512, 512}, DType::kFloat32}}}),
        "image_features", 1664 * 768);
    auto document_ids = config_.document_ids;
    const auto document = embed(document_ids, images);
    return {maxsim(query, document), internal::ScoreKind::Unbounded};
}
} // namespace trtmc::colultravbert
