/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/slanext/runtime/image.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <initializer_list>
#include <mutex>
#include <stdexcept>

namespace trtmc::slanext {
namespace {

constexpr int kHiddenSize = 512;
constexpr int kFeatureCount = 256;
constexpr int kVocabularySize = 50;
constexpr int kMaxSteps = 501;
constexpr int kBos = 0;
constexpr int kEos = kVocabularySize - 1;
using Shape = std::vector<std::int64_t>;
constexpr DType kFloat = DType::kFloat32;

internal::ImageView image_request(const internal::ImagesTextToTextRequest& request) {
    if (!request.tools.empty() || request.messages.size() != 1 ||
        request.messages[0].role != internal::MessageRole::User)
        throw std::invalid_argument("SLANeXt requires one user message without tools");
    const internal::ImageView* image = nullptr;
    for (const auto& part : request.messages[0].parts) {
        if (const auto* candidate = std::get_if<internal::ImageView>(&part)) {
            if (image)
                throw std::invalid_argument("SLANeXt requires one image");
            image = candidate;
        } else if (const auto* text = std::get_if<internal::TextPartView>(&part)) {
            if (!text->text.empty())
                throw std::invalid_argument("SLANeXt accepts only an empty prompt");
        } else {
            throw std::invalid_argument("SLANeXt requires image-only input");
        }
    }
    if (!image)
        throw std::invalid_argument("SLANeXt requires one image");
    return *image;
}

std::string html_token(int id) {
    constexpr std::array<std::string_view, 9> tags{
        "<thead>", "</thead>", "<tbody>", "</tbody>", "<tr>", "</tr>", "<td", ">", "</td>"};
    if (id >= 1 && id <= static_cast<int>(tags.size()))
        return std::string(tags[id - 1]);
    if (id >= 10 && id <= 28)
        return " colspan=\"" + std::to_string(id - 8) + "\"";
    if (id >= 29 && id <= 47)
        return " rowspan=\"" + std::to_string(id - 27) + "\"";
    if (id == 48)
        return "<td></td>";
    throw std::runtime_error("SLANeXt emitted an invalid HTML token");
}

void check_tensors(const std::vector<TensorInfo>& actual,
                   std::initializer_list<TensorInfo> expected) {
    if (actual.size() != expected.size())
        throw std::runtime_error("SLANeXt engine tensor count differs from its contract");
    for (const auto& tensor : expected) {
        const auto found = std::find_if(actual.begin(), actual.end(), [&](const auto& item) {
            return item.name == tensor.name && item.shape == tensor.shape &&
                   item.dtype == tensor.dtype;
        });
        if (found == actual.end())
            throw std::runtime_error("SLANeXt engine tensor is incompatible: " + tensor.name);
    }
}

std::unique_ptr<ITrtModule> load_engine(const FamilyContext& context, const char* section) {
    const auto plan = context.reader.read_section(section);
    if (plan.empty())
        throw std::runtime_error(std::string("Missing SLANeXt bundle section: ") + section);
    auto module = context.backend.create_module(plan.data(), plan.size(), {});
    if (!module || !module->ok())
        throw std::runtime_error(std::string("Failed to load SLANeXt engine: ") + section);
    module->set_timing_label(std::string("slanext/") + section);
    return module;
}

TensorMap infer(std::unique_ptr<ITrtModule>& module, const TensorMap& inputs) {
    try {
        return module->forward(inputs);
    } catch (...) {
        // An incomplete submission can still have copies referencing host input buffers.
        try {
            module->sync();
        } catch (...) {
            // Retire the failed context while preserving the original failure.
        }
        module.reset();
        throw;
    }
}

std::vector<float> read_output(const TensorMap& outputs, const char* name, const Shape& shape) {
    const auto found = outputs.find(name);
    if (found == outputs.end() || found->second.dtype != kFloat || found->second.shape != shape ||
        !found->second.data)
        throw std::runtime_error(std::string("Invalid SLANeXt engine output: ") + name);
    const auto* data = static_cast<const float*>(found->second.data);
    const auto* end = data + found->second.numel();
    if (!std::all_of(data, end, [](float value) { return std::isfinite(value); }))
        throw std::runtime_error(std::string("Nonfinite SLANeXt engine output: ") + name);
    return {data, end};
}

class Pipeline final : public internal::IModel, public internal::IImagesTextToText {
  public:
    Pipeline(std::unique_ptr<ITrtModule> encoder, std::unique_ptr<ITrtModule> decoder)
        : encoder_(std::move(encoder)), decoder_(std::move(decoder)) {
        check_tensors(encoder_->input_info(), {{"pixel_values", {1, 3, kImageSize, kImageSize}}});
        check_tensors(encoder_->output_info(),
                      {{"image_features", {kFeatureCount, kHiddenSize}},
                       {"attention_features", {kFeatureCount, kHiddenSize}}});
        check_tensors(decoder_->input_info(), {{"image_features", {kFeatureCount, kHiddenSize}},
                                               {"attention_features", {kFeatureCount, kHiddenSize}},
                                               {"previous_hidden", {1, kHiddenSize}},
                                               {"previous_token", {1, kVocabularySize}}});
        check_tensors(decoder_->output_info(),
                      {{"logits", {1, kVocabularySize}}, {"next_hidden", {1, kHiddenSize}}});
    }

    const char* task() const noexcept override { return IImagesTextToText::kTask.data(); }

    std::vector<internal::TaskInstance> task_bindings() override {
        return {internal::bind<internal::IImagesTextToText>(*this)};
    }

    TextResult run(const internal::ImagesTextToTextRequest& request,
                   internal::ConfigView config) override {
        if (!config.empty())
            throw internal::ConfigError("SLANeXt uses its fixed greedy output profile");
        auto pixels = preprocess(image_request(request));
        const std::lock_guard lock(mutex_);
        if (!encoder_ || !decoder_)
            throw std::runtime_error("SLANeXt context failed and the model must be reloaded");
        const auto started = std::chrono::steady_clock::now();
        const auto encoded = infer(
            encoder_, {{"pixel_values", {pixels.data(), {1, 3, kImageSize, kImageSize}, kFloat}}});
        const Shape feature_shape{kFeatureCount, kHiddenSize};
        auto features = read_output(encoded, "image_features", feature_shape);
        auto attention = read_output(encoded, "attention_features", feature_shape);
        const auto prefilled = std::chrono::steady_clock::now();
        std::vector<float> state(kHiddenSize, 0.0F);
        std::array<float, kVocabularySize> onehot{};
        int token = kBos;
        std::vector<std::int32_t> tokens;
        std::string text = "<html><body><table>";
        for (int iteration = 0; iteration < kMaxSteps; ++iteration) {
            onehot[token] = 1.0F;
            const auto outputs = infer(
                decoder_, {{"image_features", {features.data(), feature_shape, kFloat}},
                           {"attention_features", {attention.data(), feature_shape, kFloat}},
                           {"previous_hidden", {state.data(), {1, kHiddenSize}, kFloat}},
                           {"previous_token", {onehot.data(), {1, kVocabularySize}, kFloat}}});
            onehot[token] = 0.0F;
            const auto logits = read_output(outputs, "logits", {1, kVocabularySize});
            token =
                static_cast<int>(std::max_element(logits.begin(), logits.end()) - logits.begin());
            tokens.push_back(token);
            if (token == kEos)
                break;
            if (token != kBos)
                text += html_token(token);
            state = read_output(outputs, "next_hidden", {1, kHiddenSize});
        }
        text += "</table></body></html>";
        const auto finished = std::chrono::steady_clock::now();
        using Millis = std::chrono::duration<double, std::milli>;
        return {std::move(text), std::move(tokens), Millis(prefilled - started).count(),
                Millis(finished - prefilled).count()};
    }

  private:
    std::unique_ptr<ITrtModule> encoder_;
    std::unique_ptr<ITrtModule> decoder_;
    std::mutex mutex_;
};

} // namespace
} // namespace trtmc::slanext

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("slanext does not support --kv-cache-size");
    if (context.reader.info().family != "slanext" ||
        context.reader.info().task != trtmc::internal::IImagesTextToText::kTask)
        throw std::runtime_error("Invalid SLANeXt bundle family or Task");
    auto encoder = trtmc::slanext::load_engine(context, "encoder.plan");
    auto decoder = trtmc::slanext::load_engine(context, "decoder.plan");
    return new trtmc::slanext::Pipeline(std::move(encoder), std::move(decoder));
}
