/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/colqwen2/runtime/pipeline.h"

#include "families/colqwen2/runtime/preprocess.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
namespace trtmc::colqwen2 {
namespace {
Tensor tensor(void* p, std::vector<std::int64_t> s, DType d = DType::kFloat32) {
    Tensor t;
    t.data = p;
    t.shape = std::move(s);
    t.dtype = d;
    return t;
}
std::vector<float> output(const TensorMap& values, const std::string& name,
                          const std::vector<std::int64_t>& shape) {
    const auto i = values.find(name);
    if (i == values.end() || !i->second.data || i->second.dtype != DType::kFloat32 ||
        i->second.shape != shape)
        throw std::runtime_error("colqwen2 invalid engine output " + name);
    const auto* p = static_cast<const float*>(i->second.data);
    std::vector<float> r(p, p + i->second.numel());
    if (!std::all_of(r.begin(), r.end(), [](float v) { return std::isfinite(v); }))
        throw std::runtime_error("colqwen2 nonfinite output");
    return r;
}
} // namespace
Pipeline::Pipeline(std::unique_ptr<ITrtModule> vision, std::unique_ptr<ITrtModule> text,
                   Tokenizer tokenizer, Config config)
    : vision_(std::move(vision)), text_(std::move(text)), tokenizer_(std::move(tokenizer)),
      config_(std::move(config)) {
    if (!vision_ || !vision_->ok() || !text_ || !text_->ok() || config_.hidden_size <= 0 ||
        config_.mean.size() != 3 || config_.standard_deviation.size() != 3)
        throw std::invalid_argument("colqwen2 invalid runtime geometry");
}
MultiVectorEmbeddingResult Pipeline::embed_query(const std::string& query) {
    constexpr std::size_t max_query_bytes = 16 * 1024;
    if (query.empty() || query.size() > max_query_bytes ||
        query.find("<|image_pad|>") != std::string::npos)
        throw std::invalid_argument(
            "colqwen2 requires a nonempty text query up to 16 KiB without image placeholders");
    const auto ids = tokenizer_.encode_query(query);
    const std::lock_guard<std::mutex> lock(mutex_);
    return encode(ids, std::vector<float>(64 * config_.hidden_size), false);
}
MultiVectorEmbeddingResult Pipeline::embed_document(Span<const float> rgb, int height, int width) {
    auto pixels = preprocess(rgb, height, width, config_.mean, config_.standard_deviation);
    const auto ids = tokenizer_.encode_document();
    const std::lock_guard<std::mutex> lock(mutex_);
    auto features = output(vision_->forward({{"pixel_values", tensor(pixels.data(), {256, 1176})}}),
                           "image_features", {1, 64, config_.hidden_size});
    return encode(ids, std::move(features), true);
}
MultiVectorEmbeddingResult Pipeline::encode(const std::vector<std::int32_t>& ids,
                                            std::vector<float> features, bool image) {
    if (ids.empty() || ids.size() > 128 ||
        std::any_of(ids.begin(), ids.end(), [](auto id) { return id < 0 || id >= 151936; }))
        throw std::invalid_argument("colqwen2 input exceeds its 128-token profile");
    std::vector<std::int32_t> padded(128), indices(128);
    std::copy(ids.begin(), ids.end(), padded.begin());
    std::vector<float> mask(128);
    int visual = 0;
    for (std::size_t i = 0; i < ids.size(); ++i) {
        mask[i] = 1;
        if (ids[i] == 151655)
            indices[i] = visual++;
    }
    if (visual != (image ? 64 : 0))
        throw std::invalid_argument("colqwen2 image placeholders do not match the request");
    auto data = output(
        text_->forward({{"input_ids", tensor(padded.data(), {1, 128}, DType::kInt32)},
                        {"image_indices", tensor(indices.data(), {1, 128}, DType::kInt32)},
                        {"attention_mask", tensor(mask.data(), {1, 128})},
                        {"image_features", tensor(features.data(), {64, config_.hidden_size})}}),
        "embeddings", {1, 128, 128});
    data.resize(ids.size() * 128);
    return {std::move(data), static_cast<std::int32_t>(ids.size()), 128};
}
} // namespace trtmc::colqwen2
