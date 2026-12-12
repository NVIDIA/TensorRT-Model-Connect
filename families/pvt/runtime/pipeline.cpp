/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/pvt/runtime/pipeline.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace trtmc::pvt {

Pipeline::Pipeline(std::unique_ptr<ITrtModule> classifier, PvtPreprocessConfig preprocess,
                   std::int32_t classes)
    : classifier_(std::move(classifier)), preprocess_(std::move(preprocess)), classes_(classes) {
    if (!classifier_ || !classifier_->ok() || classes_ <= 0)
        throw std::invalid_argument("pvt requires a loaded classifier and positive class count");
}

ClassificationResult Pipeline::classify(const float* pixels, std::int32_t height,
                                        std::int32_t width) {
    if (!pixels || height <= 0 || width <= 0)
        throw std::invalid_argument("pvt source image must be nonempty");
    const auto count = static_cast<std::size_t>(height) * width * 3;
    if (!std::all_of(pixels, pixels + count, [](float value) { return std::isfinite(value); }))
        throw std::invalid_argument("pvt source image must contain finite RGB values");
    auto input = preprocess_pvt_image(pixels, height, width, preprocess_);
    Tensor tensor;
    tensor.data = input.data();
    tensor.shape = {1, 3, preprocess_.input_image_h, preprocess_.input_image_w};
    tensor.dtype = DType::kFloat32;
    const auto outputs = classifier_->forward({{"pixel_values", tensor}});
    const auto found = outputs.find("logits");
    if (found == outputs.end() || found->second.dtype != DType::kFloat32 ||
        found->second.shape != std::vector<std::int64_t>{1, classes_} || !found->second.data)
        throw std::runtime_error("pvt classifier returned invalid logits");
    const auto* values = static_cast<const float*>(found->second.data);
    ClassificationResult result;
    result.logits.assign(values, values + classes_);
    if (!std::all_of(result.logits.begin(), result.logits.end(),
                     [](float value) { return std::isfinite(value); }))
        throw std::runtime_error("pvt classifier returned nonfinite logits");
    const auto top = std::max_element(result.logits.begin(), result.logits.end());
    result.top_class = static_cast<std::int32_t>(top - result.logits.begin());
    double sum = 0;
    for (const auto value : result.logits)
        sum += std::exp(static_cast<double>(value) - *top);
    result.top_score = static_cast<float>(1 / sum);
    return result;
}

} // namespace trtmc::pvt
