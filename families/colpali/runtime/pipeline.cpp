/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/colpali/runtime/pipeline.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
namespace trtmc::colpali {
namespace {
std::vector<float> output(const TensorMap& values, const char* name, size_t count) {
    auto it = values.find(name);
    if (it == values.end() || !it->second.data || it->second.dtype != DType::kFloat32 ||
        it->second.numel() != count)
        throw std::runtime_error("colpali invalid component output");
    const auto* p = static_cast<const float*>(it->second.data);
    std::vector<float> result(p, p + count);
    for (float v : result)
        if (!std::isfinite(v))
            throw std::runtime_error("colpali nonfinite component output");
    return result;
}
} // namespace
std::vector<int32_t> query_tokens(const ITokenizer& tokenizer, const RuntimeConfig& config,
                                  std::string_view query) {
    // The published tokenizer represents at most 31 characters per token.
    constexpr size_t kMaxTokenChars = 31;
    if (query.size() > kMaxTokenChars * static_cast<size_t>(config.max_query_length))
        throw std::invalid_argument("colpali query exceeds the input byte limit");
    for (unsigned char c : query)
        if (c > 127)
            throw std::invalid_argument("colpali currently accepts ASCII queries");
    auto ids = tokenizer.encode(config.query_prefix + std::string(query) + config.query_suffix);
    if (ids.empty() || ids.size() > static_cast<size_t>(config.max_query_length))
        throw std::invalid_argument("colpali query exceeds the 50-token prefix profile");
    return ids;
}
std::vector<float> normalize_image(const internal::ImageView& image) {
    if (image.height != 448 || image.width != 448 || image.channels != 3 ||
        image.format != internal::ImageFormat::UInt8 || !image.data ||
        image.byte_size != 448 * 448 * 3)
        throw std::invalid_argument("colpali requires contiguous UInt8 RGB 448x448 documents");
    const auto* p = static_cast<const uint8_t*>(image.data);
    std::vector<float> result(3 * 448 * 448);
    for (size_t i = 0; i < 448 * 448; ++i)
        for (size_t c = 0; c < 3; ++c)
            result[c * 448 * 448 + i] = (p[i * 3 + c] / 255.F - .5F) / .5F;
    return result;
}
float maxsim(const std::vector<float>& query, const std::vector<float>& document) {
    if (query.empty() || document.empty() || query.size() % 128 || document.size() % 128)
        throw std::invalid_argument("colpali invalid MaxSim matrix geometry");
    double score = 0;
    for (size_t q = 0; q < query.size(); q += 128) {
        float best = -std::numeric_limits<float>::infinity();
        for (size_t d = 0; d < document.size(); d += 128) {
            float dot = 0;
            for (size_t k = 0; k < 128; ++k)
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
        config_.image_size != 448 || config_.feature_dim != 128 || config_.hidden_size != 2048 ||
        config_.image_tokens != 1024 || config_.max_query_length != 50 ||
        config_.document_ids.size() <= 1024 || config_.document_ids.size() > 1100)
        throw std::invalid_argument("colpali requires two engines and the published geometry");
}
std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::ITextImageToRelevance>(*this)};
}
std::vector<float> Pipeline::embed(std::vector<int32_t>& ids, std::vector<float>& images) {
    return output(
        embedding_->forward(
            {{"input_ids", {ids.data(), {1, static_cast<int64_t>(ids.size())}, DType::kInt32}},
             {"image_features", {images.data(), {1, 1024, 2048}, DType::kFloat32}}}),
        "features", ids.size() * 128);
}
internal::RelevanceResult Pipeline::run(const internal::TextImageToRelevanceRequest& request,
                                        internal::ConfigView supplied) {
    internal::validate_config({}, supplied);
    auto ids = query_tokens(*tokenizer_, config_, request.query);
    auto pixels = normalize_image(request.document);
    std::vector<float> zeros(1024 * 2048, 0);
    const auto query = embed(ids, zeros);
    auto image = output(
        vision_->forward({{"pixel_values", {pixels.data(), {1, 3, 448, 448}, DType::kFloat32}}}),
        "image_features", 1024 * 2048);
    auto document_ids = config_.document_ids;
    const auto document = embed(document_ids, image);
    return {maxsim(query, document), internal::ScoreKind::Unbounded};
}
} // namespace trtmc::colpali
