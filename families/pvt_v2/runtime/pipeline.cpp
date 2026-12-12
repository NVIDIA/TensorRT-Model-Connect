/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/pvt_v2/runtime/pipeline.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace trtmc::pvt_v2 {

namespace {

const std::vector<std::int64_t> kLogitShape{1, kClassCount};

} // namespace

Pipeline::Pipeline(std::unique_ptr<ITrtModule> classifier, PvtV2PreprocessConfig preprocess)
    : classifier_(std::move(classifier)), preprocess_(std::move(preprocess)) {
    if (!classifier_ || !classifier_->ok())
        throw std::invalid_argument("pvt_v2 requires a loaded classifier");
    const auto inputs = classifier_->input_info();
    const auto outputs = classifier_->output_info();
    const std::vector<std::int64_t> pixel_shape{1, 3, preprocess_.input_image_h,
                                                preprocess_.input_image_w};
    if (inputs.size() != 1 || inputs.front().name != "pixel_values" ||
        inputs.front().dtype != DType::kFloat32 || inputs.front().shape != pixel_shape ||
        outputs.size() != 1 || outputs.front().name != "logits" ||
        outputs.front().dtype != DType::kFloat32 || outputs.front().shape != kLogitShape)
        throw std::invalid_argument(
            "pvt_v2 classifier engine does not match the image and logit contract");
    labels_.reserve(kClassCount);
    for (std::size_t index = 0; index < kClassCount; ++index)
        labels_.push_back("LABEL_" + std::to_string(index));
}

std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::IImageToClassScores>(*this)};
}

internal::LabelScoresResult Pipeline::run(const internal::ImageToClassScoresRequest& request,
                                          internal::ConfigView config) {
    if (!config.empty())
        throw internal::ConfigError("pvt_v2 has no runtime configuration");
    const auto& image = request.image;
    if (!image.data || image.format != internal::ImageFormat::Float32 || image.channels != 3 ||
        image.height == 0 || image.height > 8192 || image.width == 0 || image.width > 8192)
        throw std::invalid_argument("pvt_v2 requires a nonempty float32 RGB image");
    const auto count = static_cast<std::size_t>(image.height) * image.width;
    if (count > 16777216 || image.byte_size != count * 3 * sizeof(float))
        throw std::invalid_argument("pvt_v2 RGB storage does not match image dimensions");
    auto input = preprocess_pvt_v2_image(static_cast<const float*>(image.data), image.height,
                                         image.width, preprocess_);
    Tensor tensor;
    tensor.data = input.data();
    tensor.shape = {1, 3, preprocess_.input_image_h, preprocess_.input_image_w};
    tensor.dtype = DType::kFloat32;
    // Execution context and output storage belong to the module.
    std::lock_guard guard(requests_);
    const auto outputs = classifier_->forward({{"pixel_values", tensor}});
    const auto found = outputs.find("logits");
    if (outputs.size() != 1 || found == outputs.end() || found->second.dtype != DType::kFloat32 ||
        found->second.shape != kLogitShape || !found->second.data)
        throw std::runtime_error("pvt_v2 classifier returned invalid logits");
    const auto* values = static_cast<const float*>(found->second.data);
    internal::LabelScoresResult result;
    result.scores.assign(values, values + kClassCount);
    if (!std::all_of(result.scores.begin(), result.scores.end(),
                     [](float score) { return std::isfinite(score); }))
        throw std::runtime_error("pvt_v2 classifier returned nonfinite logits");
    result.labels = labels_;
    result.kind = internal::ScoreKind::Logit;
    result.vocabulary_id = kVocabularyId;
    return result;
}

} // namespace trtmc::pvt_v2
