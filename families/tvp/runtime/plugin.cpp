/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "preprocess.h"
#include "tokenizer.h"
#include "trtmc/internal/model.h"
#include "trtmc/internal/video.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <cmath>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace trtmc::tvp {
namespace {

FrameNormalization frame_normalization(const BundleReader& bundle) {
    const auto bytes = bundle.read_section("preprocessor.json");
    const auto json = nlohmann::json::parse(bytes.begin(), bytes.end());
    FrameNormalization normalization{json.at("mean"), json.at("std")};
    for (size_t channel = 0; channel < 3; ++channel) {
        if (!std::isfinite(normalization.mean[channel]) ||
            !std::isfinite(normalization.std[channel]) || normalization.std[channel] <= 0)
            throw std::invalid_argument("TVP bundle has invalid frame normalization");
    }
    return normalization;
}

std::unique_ptr<ITokenizer> load_tokenizer(const BundleReader& bundle) {
    const auto json = bundle.read_section("tokenizer.json");
    auto tokenizer = CreateWordPieceTokenizer(json.data(), json.size(), false);
    if (!tokenizer || tokenizer->id_for_token("[CLS]") != 101 ||
        tokenizer->id_for_token("[SEP]") != 102 || tokenizer->id_for_token("[PAD]") != 0)
        throw std::invalid_argument("TVP requires the BERT uncased WordPiece tokenizer");
    return tokenizer;
}

class Grounding final : public internal::IModel, public internal::ITextVideoToTemporalSpan {
  public:
    explicit Grounding(const FamilyContext& context)
        : tokenizer_(load_tokenizer(context.reader)),
          normalization_(frame_normalization(context.reader)) {
        const auto plan = context.reader.read_section("engine.plan");
        module_ = context.backend.create_module(plan.data(), plan.size(), {});
        if (!module_ || !module_->ok() || !module_->has_input("frames") ||
            !module_->has_input("token_ids") || !module_->has_input("token_mask") ||
            !module_->has_output("normalized_span"))
            throw std::runtime_error("TVP bundle does not contain a compatible engine");
    }

    const char* task() const noexcept override { return kTask.data(); }
    std::vector<internal::TaskInstance> task_bindings() override {
        return {internal::bind<internal::ITextVideoToTemporalSpan>(*this)};
    }

    internal::TemporalSpan run(const internal::TextVideoToTemporalSpanRequest& request,
                               internal::ConfigView config) override {
        internal::validate_config({}, config);
        if (request.video.frames.size() != kNumFrames)
            throw std::invalid_argument("TVP requires exactly 48 sampled frames");
        auto encoded = tokenizer_->encode(std::string(request.query));
        encoded.resize(std::min<size_t>(encoded.size(), kTextLength - 2));
        std::array<int32_t, kTextLength> ids{}, mask{};
        ids.front() = 101;
        std::copy(encoded.begin(), encoded.end(), ids.begin() + 1);
        ids[encoded.size() + 1] = 102;
        std::fill_n(mask.begin(), encoded.size() + 2, 1);
        constexpr size_t frame_elements = 3 * kFrameSize * kFrameSize;
        std::vector<float> frames(kNumFrames * frame_elements);
        for (size_t index = 0; index < kNumFrames; ++index)
            preprocess(request.video.frames[index], normalization_,
                       frames.data() + index * frame_elements);
        const auto outputs = module_->forward(
            {{"token_ids", {ids.data(), {1, kTextLength}, DType::kInt32}},
             {"token_mask", {mask.data(), {1, kTextLength}, DType::kInt32}},
             {"frames",
              {frames.data(), {1, kNumFrames, 3, kFrameSize, kFrameSize}, DType::kFloat32}}});
        const auto& span = outputs.at("normalized_span");
        if (!span.data || span.dtype != DType::kFloat32 || span.numel() != 2)
            throw std::runtime_error("TVP engine returned an invalid normalized span tensor");
        const auto values = static_cast<const float*>(span.data);
        return {values[0] * request.duration_seconds, values[1] * request.duration_seconds};
    }

  private:
    std::unique_ptr<ITokenizer> tokenizer_;
    FrameNormalization normalization_;
    std::unique_ptr<ITrtModule> module_;
};

} // namespace
} // namespace trtmc::tvp

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("tvp does not support --kv-cache-size");
    return new trtmc::tvp::Grounding(context);
}
