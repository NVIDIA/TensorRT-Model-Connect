/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/pvt/runtime/pipeline.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace trtmc::pvt {

Pipeline::Pipeline(std::unique_ptr<ITrtModule> classifier, PvtPreprocessConfig preprocess,
                   std::int32_t classes, std::vector<std::string> labels, std::string vocabulary_id)
    : classifier_(std::move(classifier)), preprocess_(std::move(preprocess)), classes_(classes),
      labels_(std::move(labels)), vocabulary_id_(std::move(vocabulary_id)) {
    if (!classifier_ || !classifier_->ok() || classes_ <= 0)
        throw std::invalid_argument("pvt requires a loaded classifier and positive class count");
    if (!labels_.empty() && labels_.size() != static_cast<std::size_t>(classes_))
        throw std::invalid_argument("pvt label count must match the classifier output");
    if (vocabulary_id_.empty() && std::any_of(labels_.begin(), labels_.end(),
                                              [](const auto& label) { return label.empty(); }))
        throw std::invalid_argument("pvt unnamed labels require a vocabulary identifier");

    const auto inputs = classifier_->input_info();
    const auto outputs = classifier_->output_info();
    const std::vector<std::int64_t> input_shape{1, 3, preprocess_.input_image_h,
                                                preprocess_.input_image_w};
    if (inputs.size() != 1 || inputs.front().name != "pixel_values" ||
        inputs.front().dtype != DType::kFloat32 || inputs.front().shape != input_shape ||
        outputs.size() != 1 || outputs.front().name != "logits" ||
        outputs.front().dtype != DType::kFloat32 ||
        outputs.front().shape != std::vector<std::int64_t>{1, classes_})
        throw std::invalid_argument("pvt classifier input or output does not match the bundle");
}

std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::IImageToClassScores>(*this)};
}

internal::LabelScoresResult Pipeline::run(const internal::ImageToClassScoresRequest& request,
                                          internal::ConfigView config) {
    if (!config.empty())
        throw internal::ConfigError("pvt has no runtime configuration");
    const auto& image = request.image;
    if (!image.data || image.format != internal::ImageFormat::Float32 || image.channels != 3 ||
        !image.height || !image.width || image.height > 8192 || image.width > 8192)
        throw std::invalid_argument("pvt requires a nonempty float32 RGB image within size limits");
    const auto area = static_cast<std::size_t>(image.height) * image.width;
    if (area > 16777216 || image.byte_size != area * 3 * sizeof(float))
        throw std::invalid_argument("pvt invalid RGB image size");
    const auto* pixels = static_cast<const float*>(image.data);
    if (!std::all_of(pixels, pixels + area * 3, [](float value) { return std::isfinite(value); }))
        throw std::invalid_argument("pvt source image must contain finite RGB values");

    auto input = preprocess_pvt_image(pixels, image.height, image.width, preprocess_);
    Tensor tensor;
    tensor.data = input.data();
    tensor.shape = {1, 3, preprocess_.input_image_h, preprocess_.input_image_w};
    tensor.dtype = DType::kFloat32;
    internal::LabelScoresResult result;
    {
        // The next forward call can reuse the module's output buffer.
        std::lock_guard guard(inference_mutex_);
        const auto outputs = classifier_->forward({{"pixel_values", tensor}});
        const auto found = outputs.find("logits");
        if (outputs.size() != 1 || found == outputs.end() ||
            found->second.dtype != DType::kFloat32 ||
            found->second.shape != std::vector<std::int64_t>{1, classes_} || !found->second.data)
            throw std::runtime_error("pvt classifier returned invalid logits");
        const auto* values = static_cast<const float*>(found->second.data);
        result.scores.assign(values, values + classes_);
    }
    if (!std::all_of(result.scores.begin(), result.scores.end(),
                     [](float value) { return std::isfinite(value); }))
        throw std::runtime_error("pvt classifier returned nonfinite logits");
    result.kind = internal::ScoreKind::Logit;
    result.labels = labels_;
    result.vocabulary_id = vocabulary_id_;
    return result;
}

} // namespace trtmc::pvt
