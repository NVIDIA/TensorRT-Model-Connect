/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/x_clip/runtime/frontend.h"
#include "trtmc/internal/features.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <stdexcept>

namespace trtmc::x_clip {
namespace {

const std::vector<std::int64_t> kPixelsShape{kFrames, 3, kFrameSize, kFrameSize};
const std::vector<std::int64_t> kVideoShape{1, 1, kEmbeddingSize};
const std::vector<std::int64_t> kPatchesShape{1, kPatchCount, kEmbeddingSize};
const std::vector<std::int64_t> kIdsShape{kTextLength};
const std::vector<std::int64_t> kScalarShape{1};

struct Binding {
    const char* name;
    const std::vector<std::int64_t>& shape;
    DType dtype = DType::kFloat32;
};

void require_bindings(const std::vector<TensorInfo>& actual,
                      std::initializer_list<Binding> expected) {
    if (actual.size() != expected.size())
        throw std::runtime_error("X-CLIP engine has an unexpected binding count");
    for (const auto& binding : expected) {
        const auto found = std::find_if(actual.begin(), actual.end(), [&](const auto& tensor) {
            return tensor.name == binding.name;
        });
        if (found == actual.end() || found->dtype != binding.dtype || found->shape != binding.shape)
            throw std::runtime_error(std::string("X-CLIP invalid engine binding: ") + binding.name);
    }
}

const Tensor& require_output(const TensorMap& outputs, const Binding& binding) {
    const auto found = outputs.find(binding.name);
    if (found == outputs.end() || !found->second.data || found->second.dtype != binding.dtype ||
        found->second.shape != binding.shape)
        throw std::runtime_error(std::string("X-CLIP invalid engine output: ") + binding.name);
    const auto& tensor = found->second;
    const auto* values = static_cast<const float*>(tensor.data);
    if (!std::all_of(values, values + tensor.numel(),
                     [](float value) { return std::isfinite(value); }))
        throw std::runtime_error(std::string("X-CLIP nonfinite engine output: ") + binding.name);
    return tensor;
}

std::vector<char> section(const BundleReader& reader, const char* name, std::size_t maximum) {
    const auto* entry = reader.find_section(name);
    if (entry == nullptr || entry->length == 0 || entry->length > maximum)
        throw std::invalid_argument(std::string("X-CLIP invalid bundle section: ") + name);
    return reader.read_section(name);
}

std::unique_ptr<ITrtModule> engine(const FamilyContext& context, const char* name) {
    constexpr std::size_t kMaxEngineBytes = std::size_t{4} << 30;
    const auto data = section(context.reader, name, kMaxEngineBytes);
    auto model = context.backend.create_module(data.data(), data.size(), {});
    if (!model || !model->ok())
        throw std::runtime_error(std::string("X-CLIP could not load engine: ") + name);
    return model;
}

class Pipeline final : public internal::IModel, public internal::ITextVideoToRelevance {
  public:
    Pipeline(const FamilyContext& context, std::string_view tokenizer_json)
        : tokenizer_(tokenizer_json), video_(engine(context, "video.plan")),
          scoring_(engine(context, "scoring.plan")) {
        require_bindings(video_->input_info(), {{"pixels", kPixelsShape}});
        require_bindings(video_->output_info(),
                         {{"video", kVideoShape}, {"patches", kPatchesShape}});
        require_bindings(scoring_->input_info(), {{"ids", kIdsShape, DType::kInt32},
                                                  {"eos", kScalarShape, DType::kInt32},
                                                  {"video", kVideoShape},
                                                  {"patches", kPatchesShape}});
        require_bindings(scoring_->output_info(), {{"logit", kScalarShape}});
    }

    const char* task() const noexcept override { return kTask.data(); }

    std::vector<internal::TaskInstance> task_bindings() override {
        return {internal::bind<ITextVideoToRelevance>(*this)};
    }

    std::vector<float> run(const internal::TextVideoToRelevanceRequest& request,
                           internal::ConfigView config) override {
        internal::validate_config({}, config);
        if (request.video.frames.size() != kFrames)
            throw std::invalid_argument("X-CLIP requires exactly 32 ordered frames");
        if (request.candidates.empty() || request.candidates.size() > kMaxCandidates)
            throw std::invalid_argument("X-CLIP requires between 1 and 256 candidate texts");

        std::vector<TextInput> texts;
        texts.reserve(request.candidates.size());
        for (const auto candidate : request.candidates)
            texts.push_back(tokenizer_.encode(candidate));
        std::vector<float> pixels(kFrames * kFrameElements);
        for (std::size_t i = 0; i < kFrames; ++i)
            prepare_frame(request.video.frames[i], pixels.data() + i * kFrameElements);

        const auto images = video_->forward({{"pixels", {pixels.data(), kPixelsShape}}});
        const auto& video = require_output(images, {"video", kVideoShape});
        const auto& patches = require_output(images, {"patches", kPatchesShape});
        TensorMap inputs{{"video", video}, {"patches", patches}};
        std::vector<float> scores;
        scores.reserve(texts.size());
        for (auto& text : texts) {
            inputs.insert_or_assign("ids", Tensor{text.ids.data(), kIdsShape, DType::kInt32});
            inputs.insert_or_assign("eos", Tensor{&text.eos_index, kScalarShape, DType::kInt32});
            const auto outputs = scoring_->forward(inputs);
            const auto& score = require_output(outputs, {"logit", kScalarShape});
            scores.push_back(*static_cast<const float*>(score.data));
        }
        return scores;
    }

  private:
    Tokenizer tokenizer_;
    std::unique_ptr<ITrtModule> video_;
    std::unique_ptr<ITrtModule> scoring_;
};

} // namespace
} // namespace trtmc::x_clip

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.reader.info().family != "x_clip" ||
        context.reader.info().task != trtmc::internal::ITextVideoToRelevance::kTask ||
        context.reader.info().backend != "trt")
        throw std::invalid_argument("unsupported X-CLIP bundle metadata");
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("x_clip does not support --kv-cache-size");
    const auto data = trtmc::x_clip::section(context.reader, "tokenizer.json", 4 * 1024 * 1024);
    return new trtmc::x_clip::Pipeline(context, {data.data(), data.size()});
}
