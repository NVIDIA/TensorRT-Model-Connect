/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/lilt/runtime/document.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <cmath>
#include <nlohmann/json.hpp>

namespace trtmc::lilt {
namespace {

constexpr auto kDocumentTask = "document_words_to_token_features";

std::vector<char> section(const BundleReader& reader, const char* name, uint64_t limit) {
    const auto* found = reader.find_section(name);
    if (!found || found->length == 0 || found->length > limit)
        throw std::invalid_argument(std::string("Invalid LiLT bundle section: ") + name);
    return reader.read_section(name);
}

int32_t dimension(const nlohmann::json& profile, const char* name, uint64_t min, uint64_t max) {
    const auto& value = profile.at(name);
    if (!value.is_number_unsigned() || value.get<uint64_t>() < min || value.get<uint64_t>() > max)
        throw std::invalid_argument(std::string("Invalid LiLT profile dimension: ") + name);
    return value.get<int32_t>();
}

void validate_engine(const ITrtModule& engine, int64_t length, int64_t width) {
    const auto inputs = engine.input_info();
    const auto outputs = engine.output_info();
    const auto matches = [](const auto& infos, const char* name, DType dtype,
                            const std::vector<int64_t>& shape) {
        return std::any_of(infos.begin(), infos.end(), [&](const TensorInfo& info) {
            return info.name == name && info.dtype == dtype && info.shape == shape;
        });
    };
    if (inputs.size() != 4 || outputs.size() != 1 ||
        !matches(inputs, "input_ids", DType::kInt32, {length}) ||
        !matches(inputs, "attention_mask", DType::kInt32, {length}) ||
        !matches(inputs, "position_ids", DType::kInt32, {length}) ||
        !matches(inputs, "layout_indices", DType::kInt32, {length, 6}) ||
        !matches(outputs, "features", DType::kFloat32, {length, width}))
        throw std::invalid_argument("LiLT engine tensors do not match the bundle profile");
}

Tensor tensor(std::vector<int32_t>& values, std::vector<int64_t> shape) {
    Tensor result;
    result.data = values.data();
    result.shape = std::move(shape);
    result.dtype = DType::kInt32;
    return result;
}

class Pipeline final : public internal::IModel, public internal::IDocumentWordsToTokenFeatures {
  public:
    Pipeline(std::unique_ptr<ITrtModule> engine, Tokenizer tokenizer, int64_t length, int64_t width)
        : engine_(std::move(engine)), tokenizer_(std::move(tokenizer)), length_(length),
          width_(width) {}

    const char* task() const noexcept override { return kDocumentTask; }

    std::vector<internal::TaskInstance> task_bindings() override {
        return {internal::bind<internal::IDocumentWordsToTokenFeatures>(*this)};
    }

    internal::DocumentTokenFeaturesResult
    run(const internal::DocumentWordsToTokenFeaturesRequest& input,
        internal::ConfigView options) override {
        internal::validate_config({}, options);
        auto doc = encode_document(tokenizer_, input, length_);
        const auto outputs =
            engine_->forward({{"input_ids", tensor(doc.ids, {length_})},
                              {"attention_mask", tensor(doc.mask, {length_})},
                              {"position_ids", tensor(doc.positions, {length_})},
                              {"layout_indices", tensor(doc.layout, {length_, 6})}});
        const auto found = outputs.find("features");
        if (found == outputs.end() || found->second.dtype != DType::kFloat32 ||
            found->second.shape != std::vector<int64_t>{length_, width_} || !found->second.data)
            throw std::runtime_error("Invalid LiLT feature output");
        const auto* values = static_cast<const float*>(found->second.data);
        const auto* end = values + length_ * width_;
        if (std::any_of(values, end, [](float value) { return !std::isfinite(value); }))
            throw std::runtime_error("Nonfinite LiLT feature output");

        internal::DocumentTokenFeaturesResult result;
        result.features.rows = length_;
        result.features.columns = width_;
        result.features.values.assign(values, end);
        result.source_word_count = input.words.size();
        result.tokens = std::move(doc.tokens);
        return result;
    }

  private:
    std::unique_ptr<ITrtModule> engine_;
    Tokenizer tokenizer_;
    int64_t length_, width_;
};

} // namespace
} // namespace trtmc::lilt

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    using namespace trtmc;
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("lilt does not support --kv-cache-size");
    if (context.reader.info().task != lilt::kDocumentTask)
        throw std::invalid_argument("LiLT requires the document words to token features task");

    const auto profile_bytes = lilt::section(context.reader, "runtime.json", 4096);
    const auto profile = nlohmann::json::parse(profile_bytes);
    const auto length = lilt::dimension(profile, "sequence_length", 4, 512);
    const auto width = lilt::dimension(profile, "hidden_size", 6, 1024);
    const auto vocab = lilt::dimension(profile, "vocab_size", 5, 50265);
    const auto tokenizer_bytes = lilt::section(context.reader, "tokenizer.json", 8 * 1024 * 1024);
    lilt::Tokenizer tokenizer({tokenizer_bytes.data(), tokenizer_bytes.size()}, vocab);
    const auto plan = lilt::section(context.reader, "model.plan", 4ULL * 1024 * 1024 * 1024);
    auto engine = context.backend.create_module(plan.data(), plan.size(), {});
    if (!engine || !engine->ok())
        throw std::runtime_error("LiLT engine failed to load");
    lilt::validate_engine(*engine, length, width);
    return new lilt::Pipeline(std::move(engine), std::move(tokenizer), length, width);
}
