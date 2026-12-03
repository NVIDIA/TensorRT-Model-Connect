/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/vivit/runtime/pipeline.h"

#include "families/vivit/runtime/image_preprocess.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
namespace trtmc::vivit {
Pipeline::Pipeline(std::unique_ptr<ITrtModule> classifier, std::int32_t classes)
    : classifier_(std::move(classifier)), classes_(classes) {
    if (!classifier_ || !classifier_->ok() || classes_ != 400)
        throw std::invalid_argument("vivit requires a loaded 400-class classifier");
}
ClassificationResult Pipeline::classify(const VideoClassificationRequest& request) {
    const std::lock_guard lock(execution_);
    if (request.frames.size() != 32)
        throw std::invalid_argument("vivit requires exactly 32 ordered RGB frames");
    // Preprocess every frame before execution, so malformed clips never partially run.
    constexpr std::size_t plane = 224 * 224;
    std::vector<float> input(3 * 32 * plane);
    for (std::size_t i = 0; i < request.frames.size(); ++i) {
        const auto& f = request.frames[i];
        if (!f.pixels || f.height < 1 || f.width < 1 || f.height > 8192 || f.width > 8192 ||
            f.element_count != static_cast<std::size_t>(f.height) * f.width * 3)
            throw std::invalid_argument("vivit invalid frame storage or geometry");
        std::vector<float> converted;
        const float* pixels = nullptr;
        if (f.format == VideoFrameFormat::kRgbFloat32) {
            pixels = static_cast<const float*>(f.pixels);
        } else if (f.format == VideoFrameFormat::kRgb8) {
            const auto* bytes = static_cast<const std::uint8_t*>(f.pixels);
            converted.resize(f.element_count);
            std::transform(bytes, bytes + f.element_count, converted.begin(),
                           [](std::uint8_t x) { return x / 255.F; });
            pixels = converted.data();
        } else {
            throw std::invalid_argument("vivit unsupported frame format");
        }
        const auto frame = preprocess_vivit_image(pixels, f.height, f.width);
        for (std::size_t c = 0; c < 3; ++c)
            std::copy_n(frame.data() + c * plane, plane, input.data() + (c * 32 + i) * plane);
    }
    Tensor tensor;
    tensor.data = input.data();
    tensor.shape = {1, 3, 32, 224, 224};
    tensor.dtype = DType::kFloat32;
    const auto outputs = classifier_->forward({{"pixel_values", tensor}});
    const auto found = outputs.find("logits");
    if (found == outputs.end() || !found->second.data || found->second.dtype != DType::kFloat32 ||
        found->second.shape != std::vector<std::int64_t>{1, classes_})
        throw std::runtime_error("vivit classifier returned invalid logits");
    const auto* values = static_cast<const float*>(found->second.data);
    ClassificationResult result;
    result.logits.assign(values, values + classes_);
    if (!std::all_of(result.logits.begin(), result.logits.end(),
                     [](float x) { return std::isfinite(x); }))
        throw std::runtime_error("vivit classifier returned nonfinite logits");
    const auto top = std::max_element(result.logits.begin(), result.logits.end());
    result.top_class = static_cast<std::int32_t>(top - result.logits.begin());
    double denominator = 0;
    for (float x : result.logits)
        denominator += std::exp(static_cast<double>(x) - *top);
    result.top_score = static_cast<float>(1 / denominator);
    return result;
}
} // namespace trtmc::vivit
