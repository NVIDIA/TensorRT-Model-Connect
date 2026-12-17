/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/donut/runtime/pipeline.h"

#include "families/donut/runtime/bundle_config.h"
#include "families/donut/runtime/image_preprocess.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace trtmc::donut {
namespace {

const std::vector<std::int64_t> kPixelShape{1, 3, kImageHeight, kImageWidth};
const std::vector<std::int64_t> kLogitShape{1, kClassCount};

} // namespace

Pipeline::Pipeline(std::unique_ptr<ITrtModule> engine, std::vector<std::string> labels)
    : engine_(std::move(engine)), labels_(std::move(labels)) {
    if (!engine_ || !engine_->ok())
        throw std::runtime_error("Donut engine failed to load");
    const auto inputs = engine_->input_info();
    const auto outputs = engine_->output_info();
    if (inputs.size() != 1 || inputs.front().name != "pixel_values" ||
        inputs.front().dtype != DType::kFloat32 || inputs.front().shape != kPixelShape ||
        outputs.size() != 1 || outputs.front().name != "logits" ||
        outputs.front().dtype != DType::kFloat32 || outputs.front().shape != kLogitShape)
        throw std::runtime_error("Donut engine I/O does not match its runtime contract");
}

std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::IImageToClassScores>(*this)};
}

internal::LabelScoresResult Pipeline::run(const internal::ImageToClassScoresRequest& request,
                                          internal::ConfigView config) {
    if (!config.empty())
        throw internal::ConfigError("Donut has no runtime configuration");
    const auto& image = request.image;
    const auto count = static_cast<std::uint64_t>(image.height) * image.width;
    if (image.data == nullptr || image.format != internal::ImageFormat::Float32 ||
        image.channels != 3 || count == 0 || count > kMaxPixels ||
        image.byte_size != count * 3 * sizeof(float))
        throw std::invalid_argument("Donut requires contiguous float32 RGB input");
    auto values = preprocess_image(static_cast<const float*>(image.data), image.height, image.width,
                                   kImageHeight, kImageWidth);
    Tensor input;
    input.data = values.data();
    input.shape = kPixelShape;
    input.dtype = DType::kFloat32;

    std::lock_guard<std::mutex> lock(engine_mutex_);
    const auto outputs = engine_->forward({{"pixel_values", input}});
    const auto found = outputs.find("logits");
    if (outputs.size() != 1 || found == outputs.end() || found->second.data == nullptr ||
        found->second.dtype != DType::kFloat32 || found->second.shape != kLogitShape)
        throw std::runtime_error("Donut returned invalid logits");
    internal::LabelScoresResult result;
    result.scores.resize(kClassCount);
    std::memcpy(result.scores.data(), found->second.data, kClassCount * sizeof(float));
    if (!std::all_of(result.scores.begin(), result.scores.end(),
                     [](float score) { return std::isfinite(score); }))
        throw std::runtime_error("Donut returned nonfinite logits");
    result.kind = internal::ScoreKind::Logit;
    result.labels = labels_;
    result.vocabulary_id = kVocabularyId;
    return result;
}

} // namespace trtmc::donut
