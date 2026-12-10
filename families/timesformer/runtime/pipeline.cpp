/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/timesformer/runtime/pipeline.h"

#include "families/timesformer/runtime/preprocess.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace trtmc::timesformer {
namespace {

const std::vector<std::int64_t> kInputShape{kFrames, 3, kImageSize, kImageSize};
const std::vector<std::int64_t> kOutputShape{1, kClasses};

bool matches(const std::vector<TensorInfo>& entries, const char* name,
             const std::vector<std::int64_t>& shape) {
    return entries.size() == 1 && entries[0].name == name && entries[0].shape == shape &&
           entries[0].dtype == DType::kFloat32;
}

} // namespace

Pipeline::Pipeline(std::unique_ptr<ITrtModule> classifier) : classifier_(std::move(classifier)) {
    if (!classifier_ || !classifier_->ok() ||
        !matches(classifier_->input_info(), "pixel_values", kInputShape) ||
        !matches(classifier_->output_info(), "logits", kOutputShape))
        throw std::invalid_argument("timesformer bundle has incompatible engine I/O");
}

ClassificationResult Pipeline::classify(const VideoClassificationRequest& request) {
    if (request.frames.size() != kFrames)
        throw std::invalid_argument("timesformer requires exactly eight ordered RGB frames");

    std::vector<float> pixels;
    pixels.reserve(kFrames * 3 * kImageSize * kImageSize);
    for (const auto& frame : request.frames) {
        const auto normalized = preprocess(frame);
        pixels.insert(pixels.end(), normalized.begin(), normalized.end());
    }

    Tensor input;
    input.data = pixels.data();
    input.shape = kInputShape;
    input.dtype = DType::kFloat32;
    const std::lock_guard lock(execution_);
    const auto outputs = classifier_->forward({{"pixel_values", input}});
    const auto found = outputs.find("logits");
    if (found == outputs.end() || !found->second.data || found->second.dtype != DType::kFloat32 ||
        found->second.shape != kOutputShape)
        throw std::runtime_error("timesformer classifier returned incompatible logits");
    const auto* values = static_cast<const float*>(found->second.data);
    ClassificationResult result;
    result.logits.assign(values, values + kClasses);
    if (!std::all_of(result.logits.begin(), result.logits.end(),
                     [](float value) { return std::isfinite(value); }))
        throw std::runtime_error("timesformer classifier returned nonfinite logits");

    const auto top = std::max_element(result.logits.begin(), result.logits.end());
    result.top_class = static_cast<std::int32_t>(top - result.logits.begin());
    double denominator = 0.0;
    for (float score : result.logits)
        denominator += std::exp(static_cast<double>(score) - *top);
    result.top_score = static_cast<float>(1.0 / denominator);
    return result;
}

} // namespace trtmc::timesformer
