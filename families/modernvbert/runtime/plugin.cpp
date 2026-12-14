/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/modernvbert/runtime/json.h"
#include "families/modernvbert/runtime/preprocess.h"
#include "families/modernvbert/runtime/tokenizer.h"
#include "trtmc/internal/features.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <mutex>
#include <nlohmann/json.hpp>
#include <numeric>
#include <stdexcept>

namespace trtmc::modernvbert {
namespace {

constexpr int32_t kWidth = 768;
constexpr int32_t kVocabulary = 50368;
constexpr int32_t kImageSize = 512;
constexpr int32_t kImageSequence = 64;
constexpr int32_t kImageToken = 50407;

std::vector<char> section(const BundleReader& reader, const char* name) {
    const auto* found = reader.find_section(name);
    if (!found || found->length == 0)
        throw std::runtime_error(std::string("V-SPLADE bundle is missing ") + name);
    return reader.read_section(name);
}

Tensor tensor(void* data, std::initializer_list<int64_t> shape, DType dtype) {
    Tensor output;
    output.data = data;
    output.shape = shape;
    output.dtype = dtype;
    return output;
}

const float* output(const TensorMap& tensors, const char* name, std::vector<int64_t> shape) {
    const auto found = tensors.find(name);
    if (found == tensors.end() || !found->second.data || found->second.dtype != DType::kFloat32 ||
        found->second.shape != shape)
        throw std::runtime_error(std::string("Invalid V-SPLADE output ") + name);
    return static_cast<const float*>(found->second.data);
}

void check_input(const ITrtModule& plan, const char* name, DType dtype,
                 const std::vector<int64_t>& expected, bool dynamic = false) {
    if (!plan.has_input(name))
        throw std::runtime_error(std::string("V-SPLADE plan input missing: ") + name);
    const auto shape = dynamic ? plan.input_profile_shape(name, 0, ProfileShapeSelector::kMax)
                               : plan.tensor_shape(name);
    if (plan.tensor_dtype(name) != dtype || shape != expected ||
        plan.input_rank(name) != static_cast<int32_t>(expected.size()))
        throw std::runtime_error(std::string("V-SPLADE plan input mismatch: ") + name);
}

void check_output(const ITrtModule& plan, const char* name, const std::vector<int64_t>& expected) {
    if (!plan.has_output(name) || plan.tensor_dtype(name) != DType::kFloat32 ||
        plan.tensor_shape(name) != expected)
        throw std::runtime_error(std::string("V-SPLADE plan output mismatch: ") + name);
}

void check_request_text(std::string_view text) {
    if (text.size() > kMaxRequestTextBytes)
        throw std::invalid_argument("V-SPLADE text exceeds the request byte limit");
}

TiledImage prepare(const internal::ImageView& image) {
    if (!image.data || image.format != internal::ImageFormat::Float32 || image.channels != 3 ||
        image.height == 0 || image.width == 0 || image.height > 32768 || image.width > 32768)
        throw std::invalid_argument("V-SPLADE requires a contiguous float32 RGB image");
    const auto count = static_cast<std::size_t>(image.height) * image.width * 3U;
    if (image.byte_size != count * sizeof(float))
        throw std::invalid_argument("V-SPLADE image byte size does not match its dimensions");
    return tile_image({static_cast<const float*>(image.data), count}, image.height, image.width);
}

class Pipeline final : public internal::IModel,
                       public internal::IImageToEmbedding,
                       public internal::IImageTextToEmbedding,
                       public internal::ITextToEmbedding {
  public:
    Pipeline(std::unique_ptr<ITrtModule> vision, std::unique_ptr<ITrtModule> document,
             std::string_view tokenizer, std::vector<float> query_lookup, int32_t length,
             std::string primary)
        : vision_(std::move(vision)), document_(std::move(document)), tokenizer_(tokenizer),
          query_lookup_(std::move(query_lookup)), length_(length), primary_(std::move(primary)) {}

    const char* task() const noexcept override { return primary_.c_str(); }

    std::vector<internal::TaskInstance> task_bindings() override {
        return {internal::bind<internal::IImageToEmbedding>(*this),
                internal::bind<internal::IImageTextToEmbedding>(*this),
                internal::bind<internal::ITextToEmbedding>(*this)};
    }

    internal::SemanticEmbeddingResult run(const internal::ImageToEmbeddingRequest& request,
                                          internal::ConfigView config) override {
        internal::validate_config({}, config);
        return encode_image(request.image, {});
    }

    internal::SemanticEmbeddingResult run(const internal::ImageTextToEmbeddingRequest& request,
                                          internal::ConfigView config) override {
        internal::validate_config({}, config);
        return encode_image(request.image, request.text);
    }

    internal::SemanticEmbeddingResult run(const internal::TextToEmbeddingRequest& request,
                                          internal::ConfigView config) override {
        internal::validate_config({}, config);
        check_request_text(request.text);
        auto ids = tokenizer_.encode(request.text, length_);
        switch (request.role) {
        case internal::EmbeddingRole::Query: {
            std::vector<double> accumulators(kVocabulary);
            for (const int32_t id : ids) {
                if (id >= 0 && id < kVocabulary)
                    accumulators[id] += query_lookup_[id];
            }
            std::vector<float> result;
            result.reserve(kVocabulary);
            for (const double value : accumulators) {
                if (value > std::numeric_limits<float>::max())
                    throw std::runtime_error("V-SPLADE query lookup overflowed");
                result.push_back(static_cast<float>(value));
            }
            return {std::move(result), {}, "sum", "none"};
        }
        case internal::EmbeddingRole::Default:
        case internal::EmbeddingRole::Document:
            return encode_document(std::move(ids), {});
        }
        throw std::invalid_argument("Unsupported V-SPLADE embedding role");
    }

  private:
    internal::SemanticEmbeddingResult encode_image(const internal::ImageView& image,
                                                   std::string_view text) {
        check_request_text(text);
        auto tiled = prepare(image);
        std::string prompt = "User:" + image_prompt(tiled.rows, tiled.columns, kImageSequence);
        prompt.append(text);
        prompt.append("<end_of_utterance>\nAssistant:");
        auto ids = tokenizer_.encode(prompt, length_);
        const auto placeholders =
            static_cast<std::size_t>(std::count(ids.begin(), ids.end(), kImageToken));
        if (placeholders != tiled.views.size() * kImageSequence)
            throw std::invalid_argument(
                "V-SPLADE image token count disagrees with the tiled image");
        std::vector<float> features;
        features.reserve(placeholders * kWidth);
        {
            const std::lock_guard lock(vision_mutex_);
            for (auto& view : tiled.views) {
                const auto outputs = vision_->forward(
                    {{"pixel_values",
                      tensor(view.data(), {1, 3, kImageSize, kImageSize}, DType::kFloat32)}});
                const float* values = output(outputs, "image_features", {kImageSequence, kWidth});
                features.insert(features.end(), values, values + kImageSequence * kWidth);
            }
        }
        return encode_document(std::move(ids), {features.data(), features.size()});
    }

    internal::SemanticEmbeddingResult encode_document(std::vector<int32_t> ids,
                                                      Span<const float> features) {
        std::vector<int32_t> positions(ids.size());
        std::iota(positions.begin(), positions.end(), 0);
        std::vector<float> image_rows(ids.size() * kWidth), image_mask(ids.size());
        std::size_t offset = 0;
        for (std::size_t row = 0; row < ids.size(); ++row) {
            if (!features.empty() && ids[row] == kImageToken) {
                if (features.size() - offset < kWidth)
                    throw std::invalid_argument(
                        "V-SPLADE image tokens require corresponding pixels");
                std::copy_n(features.data() + offset, kWidth, image_rows.data() + row * kWidth);
                image_mask[row] = 1.0F;
                offset += kWidth;
            }
        }
        const auto count = static_cast<int64_t>(ids.size());
        const std::lock_guard lock(document_mutex_);
        const auto outputs = document_->forward({
            {"input_ids", tensor(ids.data(), {count}, DType::kInt32)},
            {"positions", tensor(positions.data(), {count}, DType::kInt32)},
            {"image_rows", tensor(image_rows.data(), {count, kWidth}, DType::kFloat32)},
            {"image_mask", tensor(image_mask.data(), {count, 1}, DType::kFloat32)},
        });
        const auto* values = output(outputs, "embedding", {kVocabulary});
        if (std::any_of(values, values + kVocabulary,
                        [](float v) { return !std::isfinite(v) || v < 0; }))
            throw std::runtime_error("V-SPLADE produced an invalid vocabulary weight");
        return {std::vector<float>(values, values + kVocabulary), {}, "splade_max", "none"};
    }

    std::unique_ptr<ITrtModule> vision_;
    std::unique_ptr<ITrtModule> document_;
    Tokenizer tokenizer_;
    std::vector<float> query_lookup_;
    int32_t length_;
    std::string primary_;
    std::mutex vision_mutex_;
    std::mutex document_mutex_;
};

} // namespace
} // namespace trtmc::modernvbert

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    using namespace trtmc;
    using namespace trtmc::modernvbert;
    const auto& task = context.reader.info().task;
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("modernvbert does not support --kv-cache-size");
    if (task != "image_to_embedding" && task != "image_text_to_embedding" &&
        task != "text_to_embedding")
        throw std::invalid_argument(
            "V-SPLADE bundle requires an embedding Task without a KV cache");
    const auto runtime = section(context.reader, "runtime.json");
    const auto spec = parse_object({runtime.data(), runtime.size()});
    const auto& sequence = spec.at("sequence_length");
    if (!sequence.is_number_unsigned())
        throw std::runtime_error("V-SPLADE sequence_length must be an unsigned integer");
    const auto size = sequence.get<uint64_t>();
    if (size < 1200 || size > 7999)
        throw std::runtime_error("Invalid V-SPLADE runtime configuration");
    const auto length = static_cast<int32_t>(size);
    const auto lookup = section(context.reader, "query_lookup.bin");
    std::vector<float> query_weights(kVocabulary);
    if (lookup.size() != query_weights.size() * sizeof(float))
        throw std::runtime_error("Invalid V-SPLADE query lookup section size");
    std::memcpy(query_weights.data(), lookup.data(), lookup.size());
    if (std::any_of(query_weights.begin(), query_weights.end(),
                    [](float v) { return !std::isfinite(v) || v < 0; }))
        throw std::runtime_error("Invalid V-SPLADE query lookup weight");
    const auto tokenizer = section(context.reader, "tokenizer.json");
    const auto load = [&](const char* name) {
        const auto plan = section(context.reader, name);
        auto module = context.backend.create_module(plan.data(), plan.size(), {});
        if (!module || !module->ok())
            throw std::runtime_error(std::string("Failed to load V-SPLADE ") + name);
        return module;
    };
    auto vision = load("vision.plan");
    auto document = load("document.plan");
    check_input(*vision, "pixel_values", DType::kFloat32, {1, 3, kImageSize, kImageSize});
    check_output(*vision, "image_features", {kImageSequence, kWidth});
    check_input(*document, "input_ids", DType::kInt32, {length}, true);
    check_input(*document, "positions", DType::kInt32, {length}, true);
    check_input(*document, "image_mask", DType::kFloat32, {length, 1}, true);
    check_input(*document, "image_rows", DType::kFloat32, {length, kWidth}, true);
    check_output(*document, "embedding", {kVocabulary});
    return new Pipeline(std::move(vision), std::move(document),
                        {tokenizer.data(), tokenizer.size()}, std::move(query_weights), length,
                        task);
}
