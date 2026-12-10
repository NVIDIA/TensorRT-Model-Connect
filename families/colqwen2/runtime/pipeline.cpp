/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/colqwen2/runtime/pipeline.h"

#include "families/colqwen2/runtime/preprocess.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <tuple>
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
        i->second.shape != shape ||
        reinterpret_cast<std::uintptr_t>(i->second.data) % alignof(float))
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
    const auto width = config_.hidden_size;
    const auto check = [](const ITrtModule& engine, const char* name, std::vector<int64_t> dims,
                          DType dtype, bool input) {
        if (!(input ? engine.has_input(name) : engine.has_output(name)) ||
            engine.tensor_shape(name) != dims || engine.tensor_dtype(name) != dtype)
            throw std::invalid_argument(
                std::string("colqwen2 plan tensor disagrees with runtime metadata: ") + name);
    };
    check(*vision_, "pixel_values", {256, 1176}, DType::kFloat32, true);
    check(*vision_, "image_features", {1, 64, width}, DType::kFloat32, false);
    check(*text_, "input_ids", {1, 128}, DType::kInt32, true);
    check(*text_, "image_indices", {1, 128}, DType::kInt32, true);
    check(*text_, "attention_mask", {1, 128}, DType::kFloat32, true);
    check(*text_, "image_features", {64, width}, DType::kFloat32, true);
    check(*text_, "embeddings", {1, 128, 128}, DType::kFloat32, false);
}
std::vector<int32_t> Pipeline::query_ids(std::string_view query) const {
    constexpr std::size_t max_query_bytes = 16 * 1024;
    if (query.empty() || !query.data() || query.size() > max_query_bytes ||
        query.find("<|image_pad|>") != std::string::npos)
        throw std::invalid_argument(
            "colqwen2 requires a nonempty text query up to 16 KiB without image placeholders");
    return tokenizer_.encode_query(std::string(query));
}
MultiVectorEmbeddingResult Pipeline::embed_query(const std::string& query) {
    return query_vectors(query_ids(query));
}
MultiVectorEmbeddingResult Pipeline::query_vectors(const std::vector<int32_t>& ids) {
    const std::lock_guard<std::mutex> lock(mutex_);
    return encode(ids, std::vector<float>(std::size_t{64} * config_.hidden_size), false);
}
MultiVectorEmbeddingResult Pipeline::embed_document(Span<const float> rgb, int height, int width) {
    auto pixels = preprocess(rgb, height, width, config_.mean, config_.standard_deviation);
    return document_vectors(std::move(pixels));
}
MultiVectorEmbeddingResult Pipeline::document_vectors(std::vector<float> pixels) {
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
std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::IImageToRetrievalVectors>(*this),
            internal::bind<internal::ITextToTokenFeatures>(*this)};
}
internal::TokenFeaturesResult Pipeline::run(const internal::TextToTokenFeaturesRequest& request,
                                            internal::ConfigView options) {
    internal::validate_config({}, options);
    std::vector<int32_t> ids;
    std::size_t first = 0, last = 0;
    if (const auto* text = std::get_if<std::string_view>(&request.text)) {
        ids = query_ids(*text);
        std::tie(first, last) = tokenizer_.query_text_rows(ids);
    } else {
        const auto prefix = std::get<Span<const int32_t>>(request.text);
        if (prefix.empty() || prefix.size() > 128 || !prefix.data() ||
            reinterpret_cast<std::uintptr_t>(prefix.data()) % alignof(int32_t))
            throw std::invalid_argument("colqwen2 requires 1 to 128 aligned query IDs");
        ids.assign(prefix.begin(), prefix.end());
        last = ids.size(); // Exact supplied IDs are rows of the caller's one input.
    }
    auto native = query_vectors(ids);
    internal::TokenFeaturesResult result;
    result.features = {std::move(native.data), ids.size(), 128};
    result.tokens.reserve(ids.size());
    for (std::size_t i = 0; i < ids.size(); ++i)
        result.tokens.push_back({ids[i], i >= first && i < last ? 0 : -1, i});
    return result;
}
internal::FloatMatrix Pipeline::run(const internal::ImageToRetrievalVectorsRequest& request,
                                    internal::ConfigView options) {
    internal::validate_config({}, options);
    const auto& image = request.image;
    constexpr std::size_t count = 224 * 224 * 3;
    if (image.width != 224 || image.height != 224 || image.channels != 3 || !image.data)
        throw std::invalid_argument("colqwen2 requires one packed 224x224 RGB image");
    MultiVectorEmbeddingResult out;
    if (image.format == internal::ImageFormat::UInt8 && image.byte_size == count)
        out = document_vectors(preprocess({static_cast<const uint8_t*>(image.data), count}, 224,
                                          224, config_.mean, config_.standard_deviation));
    else if (image.format == internal::ImageFormat::Float32 &&
             image.byte_size == count * sizeof(float) &&
             reinterpret_cast<std::uintptr_t>(image.data) % alignof(float) == 0)
        out = embed_document({static_cast<const float*>(image.data), count}, 224, 224);
    else
        throw std::invalid_argument("colqwen2 invalid image storage");
    return {std::move(out.data), static_cast<uint64_t>(out.num_vectors),
            static_cast<uint64_t>(out.dim)};
}
} // namespace trtmc::colqwen2
