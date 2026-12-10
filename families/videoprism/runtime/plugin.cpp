/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/videoprism/runtime/frontend.h"
#include "trtmc/internal/features.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <stdexcept>

namespace trtmc::videoprism {
namespace {

const std::vector<std::int64_t> kPixelsShape{kFrames, 3, kSide, kSide};
const std::vector<std::int64_t> kEmbeddingShape{kWidth};
const std::vector<std::int64_t> kIdsShape{kTokens};
const std::vector<std::int64_t> kPaddingShape{1, 1, 1, kTokens + 1};

struct Binding {
    const char* name;
    const std::vector<std::int64_t>& shape;
    DType dtype = DType::kFloat32;
};

void require_bindings(const std::vector<TensorInfo>& actual,
                      std::initializer_list<Binding> expected) {
    if (actual.size() != expected.size())
        throw std::runtime_error("VideoPrism engine has an unexpected binding count");
    for (const auto& binding : expected) {
        const auto found = std::find_if(actual.begin(), actual.end(), [&](const auto& tensor) {
            return tensor.name == binding.name;
        });
        if (found == actual.end() || found->dtype != binding.dtype || found->shape != binding.shape)
            throw std::runtime_error(std::string("VideoPrism invalid engine binding: ") +
                                     binding.name);
    }
}

const Tensor& require_output(const TensorMap& outputs, const Binding& binding) {
    const auto found = outputs.find(binding.name);
    if (found == outputs.end() || !found->second.data || found->second.dtype != binding.dtype ||
        found->second.shape != binding.shape)
        throw std::runtime_error(std::string("VideoPrism invalid engine output: ") + binding.name);
    const auto& tensor = found->second;
    const auto* values = static_cast<const float*>(tensor.data);
    if (!std::all_of(values, values + tensor.numel(),
                     [](float value) { return std::isfinite(value); }))
        throw std::runtime_error(std::string("VideoPrism nonfinite engine output: ") +
                                 binding.name);
    return tensor;
}

std::vector<char> section(const BundleReader& reader, const char* name, std::size_t maximum) {
    const auto* entry = reader.find_section(name);
    if (entry == nullptr || entry->length == 0 || entry->length > maximum)
        throw std::invalid_argument(std::string("VideoPrism invalid bundle section: ") + name);
    return reader.read_section(name);
}

std::unique_ptr<ITrtModule> engine(const FamilyContext& context, const char* name) {
    constexpr std::size_t kMaxEngineBytes = std::size_t{4} << 30;
    const auto data = section(context.reader, name, kMaxEngineBytes);
    auto model = context.backend.create_module(data.data(), data.size(), {});
    if (!model || !model->ok())
        throw std::runtime_error(std::string("VideoPrism could not load engine: ") + name);
    return model;
}

class Pipeline final : public internal::IModel,
                       public internal::ITextVideoToRelevance,
                       public internal::ITextImageToRelevance {
  public:
    Pipeline(const FamilyContext& context, std::string_view tokenizer_json)
        : task_(context.reader.info().task), tokenizer_(tokenizer_json),
          video_(engine(context, "video.plan")), text_(engine(context, "text.plan")) {
        require_bindings(video_->input_info(), {{"pixels", kPixelsShape}});
        require_bindings(video_->output_info(), {{"embedding", kEmbeddingShape}});
        require_bindings(text_->input_info(),
                         {{"ids", kIdsShape, DType::kInt32}, {"padding", kPaddingShape}});
        require_bindings(text_->output_info(), {{"embedding", kEmbeddingShape}});
    }

    const char* task() const noexcept override { return task_.c_str(); }

    std::vector<internal::TaskInstance> task_bindings() override {
        if (task_ == internal::ITextImageToRelevance::kTask)
            return {internal::bind<internal::ITextImageToRelevance>(*this)};
        return {internal::bind<internal::ITextVideoToRelevance>(*this)};
    }

    std::vector<float> run(const internal::TextVideoToRelevanceRequest& request,
                           internal::ConfigView config) override {
        internal::validate_config({}, config);
        if (request.video.frames.size() != kFrames)
            throw std::invalid_argument("VideoPrism requires exactly 16 ordered frames");
        if (request.candidates.empty() || request.candidates.size() > kMaxCandidates)
            throw std::invalid_argument("VideoPrism requires between 1 and 256 candidate texts");

        std::vector<TextInput> texts;
        texts.reserve(request.candidates.size());
        for (const auto candidate : request.candidates)
            texts.push_back(tokenizer_.encode(candidate));
        std::vector<float> pixels(kFrames * kFrameElements);
        for (std::size_t i = 0; i < kFrames; ++i)
            prepare_frame(request.video.frames[i], pixels.data() + i * kFrameElements);
        const auto video = encode_video(pixels);

        std::vector<float> scores;
        scores.reserve(texts.size());
        for (auto& text : texts)
            scores.push_back(similarity(video, text));
        const float maximum = *std::max_element(scores.begin(), scores.end());
        double total = 0.0;
        for (auto& score : scores) {
            score = std::exp(score - maximum);
            total += score;
        }
        for (auto& score : scores)
            score = static_cast<float>(score / total);
        return scores;
    }

    internal::RelevanceResult run(const internal::TextImageToRelevanceRequest& request,
                                  internal::ConfigView config) override {
        internal::validate_config({}, config);
        auto text = tokenizer_.encode(request.query);
        std::vector<float> pixels(kFrames * kFrameElements);
        prepare_frame(request.document, pixels.data());
        for (std::size_t frame = 1; frame < kFrames; ++frame)
            std::copy_n(pixels.data(), kFrameElements, pixels.data() + frame * kFrameElements);
        return {similarity(encode_video(pixels), text), internal::ScoreKind::Unbounded};
    }

  private:
    std::array<float, kWidth> encode_video(std::vector<float>& pixels) {
        const auto outputs = video_->forward({{"pixels", {pixels.data(), kPixelsShape}}});
        const auto& tensor = require_output(outputs, {"embedding", kEmbeddingShape});
        std::array<float, kWidth> result{};
        std::copy_n(static_cast<const float*>(tensor.data), result.size(), result.begin());
        return result;
    }

    float similarity(const std::array<float, kWidth>& video, TextInput& text) {
        const auto outputs = text_->forward({
            {"ids", {text.ids.data(), kIdsShape, DType::kInt32}},
            {"padding", {text.padding.data(), kPaddingShape}},
        });
        const auto& tensor = require_output(outputs, {"embedding", kEmbeddingShape});
        const auto* values = static_cast<const float*>(tensor.data);
        double sum = 0.0;
        for (std::size_t i = 0; i < video.size(); ++i)
            sum += static_cast<double>(video[i]) * values[i];
        return static_cast<float>(sum);
    }

    std::string task_;
    Tokenizer tokenizer_;
    std::unique_ptr<ITrtModule> video_;
    std::unique_ptr<ITrtModule> text_;
};

} // namespace
} // namespace trtmc::videoprism

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.reader.info().family != "videoprism" ||
        (context.reader.info().task != trtmc::internal::ITextVideoToRelevance::kTask &&
         context.reader.info().task != trtmc::internal::ITextImageToRelevance::kTask) ||
        context.reader.info().backend != "trt")
        throw std::invalid_argument("unsupported VideoPrism bundle metadata");
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("videoprism does not support --kv-cache-size");
    const auto data = trtmc::videoprism::section(context.reader, "tokenizer.json",
                                                 trtmc::videoprism::kMaxTokenizerBytes);
    return new trtmc::videoprism::Pipeline(context, {data.data(), data.size()});
}
