/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/pp_ocrv5_mobile_rec/runtime/recognizer.h"
#include "trtmc/internal/features.h"
#include "trtmc/internal/language.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <mutex>
#include <stdexcept>
#include <variant>

namespace trtmc::pp_ocrv5_mobile_rec {
namespace {

using OcrTask = internal::IImagesTextToText;
using FeatureTask = internal::IImageToTokenFeatures;
using Shape = std::vector<std::int64_t>;
using Clock = std::chrono::steady_clock;

double elapsed(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

const internal::ImageView& single_image(const internal::ImagesTextToTextRequest& request) {
    if (!request.tools.empty() || request.messages.size() != 1 ||
        request.messages[0].role != internal::MessageRole::User)
        throw std::invalid_argument("PP-OCRv5 mobile requires one user message without tools");
    const internal::ImageView* image = nullptr;
    for (const auto& part : request.messages[0].parts) {
        const auto* view = std::get_if<internal::ImageView>(&part);
        const auto* text = std::get_if<internal::TextPartView>(&part);
        if (view && !image)
            image = view;
        else if (!text || !text->text.empty())
            throw std::invalid_argument(
                "PP-OCRv5 mobile needs one image without a text instruction");
    }
    if (!image)
        throw std::invalid_argument("PP-OCRv5 mobile needs one text-line image");
    return *image;
}

class Pipeline final : public internal::IModel,
                       public internal::IImagesTextToText,
                       public internal::IImageToTokenFeatures {
  public:
    explicit Pipeline(const FamilyContext& context)
        : ocr_(context.reader.info().task == OcrTask::kTask) {
        if (context.kv_cache_size_bytes != 0)
            throw std::invalid_argument("pp_ocrv5_mobile_rec does not support --kv-cache-size");
        if (!ocr_ && context.reader.info().task != FeatureTask::kTask)
            throw std::invalid_argument("unsupported PP-OCRv5 mobile runtime configuration");
        if (ocr_) {
            const auto bytes = context.reader.read_section("characters.json");
            characters_ = parse_characters({bytes.data(), bytes.size()});
        }
        const auto plan = context.reader.read_section("model.plan");
        if (plan.empty())
            throw std::invalid_argument("PP-OCRv5 mobile model.plan is empty");
        engine_ = context.backend.create_module(plan.data(), plan.size(), {});
        if (!engine_ || !engine_->ok() || !engine_->has_input("pixel_values") ||
            engine_->input_info().size() != 1 || engine_->output_info().size() != 1 ||
            !engine_->has_output(output_name()) || engine_->optimization_profile_count() != 1 ||
            engine_->tensor_dtype("pixel_values") != DType::kFloat32 ||
            engine_->tensor_dtype(output_name()) != DType::kFloat32)
            throw std::runtime_error("invalid PP-OCRv5 mobile engine bindings");
        // The backend exposes the initial input shape and maximum output allocation.
        if (!engine_->input_is_dynamic("pixel_values") ||
            engine_->tensor_shape("pixel_values") != Shape{1, 3, kHeight, kPadWidth} ||
            engine_->tensor_shape(output_name()) != Shape{1, (kMaxWidth + 3) / 8, columns()} ||
            engine_->input_profile_shape("pixel_values", 0, ProfileShapeSelector::kMin) !=
                Shape{1, 3, kHeight, kPadWidth} ||
            engine_->input_profile_shape("pixel_values", 0, ProfileShapeSelector::kMax) !=
                Shape{1, 3, kHeight, kMaxWidth})
            throw std::runtime_error("invalid PP-OCRv5 mobile engine profile");
    }

    const char* task() const noexcept override {
        return ocr_ ? OcrTask::kTask.data() : FeatureTask::kTask.data();
    }

    std::vector<internal::TaskInstance> task_bindings() override {
        return {ocr_ ? internal::bind<OcrTask>(*this) : internal::bind<FeatureTask>(*this)};
    }

    TextResult run(const internal::ImagesTextToTextRequest& request,
                   internal::ConfigView config) override {
        const auto started = Clock::now();
        reject_config(config);
        auto input = preprocess(single_image(request));
        const auto prepared = Clock::now();
        auto scores = infer(input);
        const auto predicted = Clock::now();
        auto result = collapse_ctc({scores.data(), scores.size()}, characters_);
        result.setup_ms = elapsed(started, prepared);
        result.prefill_ms = elapsed(prepared, predicted);
        result.decode_ms = elapsed(predicted, Clock::now());
        return result;
    }

    internal::ImageTokenFeaturesResult run(const internal::ImageToTokenFeaturesRequest& request,
                                           internal::ConfigView config) override {
        reject_config(config);
        auto input = preprocess(request.image);
        auto features = infer(input);
        const auto rows = std::min((input.image_width + 7) / 8, (input.width + 3) / 8);
        features.resize(static_cast<std::size_t>(rows) * kFeatures);
        if (!std::all_of(features.begin(), features.end(),
                         [](float v) { return std::isfinite(v); }))
            throw std::runtime_error("non-finite PP-OCRv5 mobile features");
        internal::ImageTokenFeaturesResult result;
        result.features.rows = rows;
        result.features.columns = kFeatures;
        result.features.values = std::move(features);
        result.grid_rows = 1;
        result.grid_columns = rows;
        for (int i = 0; i < rows; ++i) {
            internal::ImageFeatureToken token;
            token.grid_column = i;
            token.x_min = static_cast<float>(8 * i) / input.image_width;
            token.x_max =
                static_cast<float>(std::min(8 * (i + 1), input.image_width)) / input.image_width;
            token.y_max = 1;
            result.tokens.push_back(token);
        }
        return result;
    }

  private:
    static void reject_config(internal::ConfigView config) {
        if (!config.empty())
            throw internal::ConfigError("PP-OCRv5 mobile has no runtime options");
    }

    const char* output_name() const noexcept { return ocr_ ? "logits" : "features"; }
    int columns() const noexcept { return ocr_ ? kClasses : kFeatures; }

    std::vector<float> infer(Pixels& pixels) {
        Tensor input{pixels.values.data(), {1, 3, kHeight, pixels.width}, DType::kFloat32};
        const std::lock_guard lock(mutex_);
        const auto outputs = engine_->forward({{"pixel_values", input}});
        const auto output = outputs.find(output_name());
        if (output == outputs.end() || !output->second.data ||
            output->second.dtype != DType::kFloat32 ||
            output->second.shape != Shape{1, (pixels.width + 3) / 8, columns()})
            throw std::runtime_error("invalid PP-OCRv5 mobile inference output");
        const auto* values = static_cast<const float*>(output->second.data);
        return {values, values + output->second.numel()};
    }

    bool ocr_;
    std::vector<std::string> characters_;
    std::unique_ptr<ITrtModule> engine_;
    std::mutex mutex_;
};

} // namespace
} // namespace trtmc::pp_ocrv5_mobile_rec

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    return new trtmc::pp_ocrv5_mobile_rec::Pipeline(context);
}
