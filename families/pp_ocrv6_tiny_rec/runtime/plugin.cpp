/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/pp_ocrv6_tiny_rec/runtime/recognition.h"
#include "trtmc/internal/language.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <chrono>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <variant>

namespace trtmc::pp_ocrv6_tiny_rec {
namespace {

using Shape = std::vector<std::int64_t>;
using Clock = std::chrono::steady_clock;

// Two same-padded stride-two stem convolutions, then width-two pooling.
constexpr int timestep_count(int width) {
    return (width + 3) / 8;
}

std::vector<char> section(const BundleReader& reader, const char* name) {
    const auto* entry = reader.find_section(name);
    if (entry == nullptr || entry->length == 0)
        throw std::invalid_argument(std::string("PP-OCRv6 bundle is missing ") + name);
    return reader.read_section(name);
}

const internal::ImageView& single_image(const internal::ImagesTextToTextRequest& request) {
    if (!request.tools.empty() || request.messages.size() != 1 ||
        request.messages[0].role != internal::MessageRole::User)
        throw std::invalid_argument("PP-OCRv6 expects one user message without tools");
    const internal::ImageView* image = nullptr;
    for (const auto& part : request.messages[0].parts) {
        if (const auto* text = std::get_if<internal::TextPartView>(&part)) {
            if (!text->text.empty())
                throw std::invalid_argument("PP-OCRv6 expects an empty prompt");
        } else if (const auto* view = std::get_if<internal::ImageView>(&part); view && !image) {
            image = view;
        } else {
            throw std::invalid_argument("PP-OCRv6 expects exactly one image");
        }
    }
    if (image == nullptr)
        throw std::invalid_argument("PP-OCRv6 expects exactly one image");
    return *image;
}

class Recognizer final : public internal::IModel, public internal::IImagesTextToText {
  public:
    explicit Recognizer(const FamilyContext& context) {
        if (context.kv_cache_size_bytes != 0)
            throw std::invalid_argument("pp_ocrv6_tiny_rec does not support --kv-cache-size");
        if (context.reader.info().task != kTask)
            throw std::invalid_argument("PP-OCRv6 requires images_text_to_text");
        const auto characters = section(context.reader, "characters.json");
        alphabet_ = parse_characters({characters.data(), characters.size()});
        const auto plan = section(context.reader, "recognizer.plan");
        engine_ = context.backend.create_module(plan.data(), plan.size(), {});
        if (!engine_ || !engine_->ok() || engine_->input_info().size() != 1 ||
            engine_->output_info().size() != 1 || !engine_->has_input("pixel_values") ||
            !engine_->has_output("logits") ||
            engine_->tensor_dtype("pixel_values") != DType::kFloat32 ||
            engine_->tensor_dtype("logits") != DType::kFloat32 ||
            engine_->optimization_profile_count() != 1)
            throw std::runtime_error("PP-OCRv6 engine has invalid bindings");
        // The module reports the output buffer allocated at the maximum profile
        // shape during loading. Forward reports the actual request shape.
        if (engine_->input_profile_shape("pixel_values", 0, ProfileShapeSelector::kMin) !=
                Shape{1, 3, kHeight, kMinWidth} ||
            engine_->input_profile_shape("pixel_values", 0, ProfileShapeSelector::kMax) !=
                Shape{1, 3, kHeight, kMaxWidth} ||
            engine_->tensor_shape("logits") != Shape{1, kVocabulary, 1, timestep_count(kMaxWidth)})
            throw std::runtime_error("PP-OCRv6 engine has invalid input and output shapes");
    }

    const char* task() const noexcept override { return kTask.data(); }

    std::vector<internal::TaskInstance> task_bindings() override {
        return {internal::bind<internal::IImagesTextToText>(*this)};
    }

    TextResult run(const internal::ImagesTextToTextRequest& request,
                   internal::ConfigView config) override {
        if (!config.empty())
            throw internal::ConfigError("PP-OCRv6 has no runtime configuration");
        const auto started = Clock::now();
        auto image = prepare_image(single_image(request));
        Tensor pixels{image.pixels.data(), {1, 3, kHeight, image.width}, DType::kFloat32};
        const std::lock_guard lock(mutex_);
        const auto prepared = Clock::now();
        const auto outputs = engine_->forward({{"pixel_values", pixels}});
        const auto output = outputs.find("logits");
        const int timesteps = timestep_count(image.width);
        if (output == outputs.end() || output->second.data == nullptr ||
            output->second.dtype != DType::kFloat32 ||
            output->second.shape != Shape{1, kVocabulary, 1, timesteps})
            throw std::runtime_error("PP-OCRv6 engine returned invalid CTC logits");
        const auto predicted = Clock::now();
        auto result =
            decode_ctc(static_cast<const float*>(output->second.data), timesteps, alphabet_);
        using Milliseconds = std::chrono::duration<double, std::milli>;
        result.setup_ms = Milliseconds(prepared - started).count();
        result.prefill_ms = Milliseconds(predicted - prepared).count();
        result.decode_ms = Milliseconds(Clock::now() - predicted).count();
        return result;
    }

  private:
    std::vector<std::string> alphabet_;
    std::unique_ptr<ITrtModule> engine_;
    std::mutex mutex_;
};

} // namespace
} // namespace trtmc::pp_ocrv6_tiny_rec

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    return new trtmc::pp_ocrv6_tiny_rec::Recognizer(context);
}
