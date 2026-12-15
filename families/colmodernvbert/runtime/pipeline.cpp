/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/colmodernvbert/runtime/pipeline.h"

#include "families/colmodernvbert/runtime/image_preprocess.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
namespace trtmc::colmodernvbert {
namespace {
std::vector<float> output(const TensorMap& values, const char* name, size_t count) {
    auto it = values.find(name);
    if (it == values.end() || !it->second.data || it->second.dtype != DType::kFloat32 ||
        it->second.numel() != count)
        throw std::runtime_error("colmodernvbert invalid component output");
    const auto* p = static_cast<const float*>(it->second.data);
    std::vector<float> result(p, p + count);
    for (float v : result)
        if (!std::isfinite(v))
            throw std::runtime_error("colmodernvbert nonfinite component output");
    return result;
}
} // namespace
std::vector<int32_t> query_tokens(const ITokenizer& tokenizer, const RuntimeConfig& config,
                                  std::string_view query) {
    // The publisher ONNX table includes the added markers above config.json's vocab_size.
    constexpr int32_t query_vocab_size = 50408;
    constexpr std::string_view whitespace = " \t\r\n\f\v";
    // Added tokens can strip whitespace. Counting ordinary bytes gives a
    // conservative lower bound without rejecting valid framed queries.
    size_t ordinary_bytes = 0;
    for (unsigned char c : query) {
        if (c > 127)
            throw std::invalid_argument("colmodernvbert currently accepts ASCII queries");
        if (whitespace.find(c) == std::string_view::npos &&
            ordinary_bytes++ / tokenizer.max_token_bytes() >=
                static_cast<size_t>(config.max_query_length))
            throw std::invalid_argument(
                "colmodernvbert query exceeds the 512-token prefix profile");
    }
    auto ids = tokenizer.encode(config.query_prefix + std::string(query) + config.query_suffix);
    if (ids.empty() || ids.size() > static_cast<size_t>(config.max_query_length))
        throw std::invalid_argument("colmodernvbert query exceeds the 512-token prefix profile");
    if (std::any_of(ids.begin(), ids.end(),
                    [](int32_t id) { return id < 0 || id >= query_vocab_size; }))
        throw std::invalid_argument(
            "colmodernvbert query contains a token outside the text vocabulary");
    return ids;
}
float maxsim(const std::vector<float>& query, const std::vector<float>& document) {
    if (query.empty() || document.empty() || query.size() % 128 || document.size() % 128)
        throw std::invalid_argument("colmodernvbert invalid MaxSim matrix geometry");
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
        config_.document_tokens != 1149 || config_.max_query_length != 512)
        throw std::invalid_argument(
            "colmodernvbert requires both published components and their profiles");
}
std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::ITextImageToRelevance>(*this)};
}
std::vector<float> Pipeline::embed(std::vector<int32_t>& ids) {
    std::vector<int32_t> mask(ids.size(), 1);
    return output(
        embedding_->forward(
            {{"input_ids", {ids.data(), {1, static_cast<int64_t>(ids.size())}, DType::kInt32}},
             {"attention_mask",
              {mask.data(), {1, static_cast<int64_t>(ids.size())}, DType::kInt32}}}),
        "embeddings", ids.size() * 128);
}
internal::RelevanceResult Pipeline::run(const internal::TextImageToRelevanceRequest& request,
                                        internal::ConfigView supplied) {
    internal::validate_config({}, supplied);
    auto ids = query_tokens(*tokenizer_, config_, request.query);
    auto pixels = prepare_document(request.document);
    const auto query = embed(ids);
    const auto document =
        output(vision_->forward(
                   {{"pixel_values", {pixels.data(), {1, 17, 3, 512, 512}, DType::kFloat32}}}),
               "embeddings", config_.document_tokens * 128);
    return {maxsim(query, document), internal::ScoreKind::Unbounded};
}
} // namespace trtmc::colmodernvbert
