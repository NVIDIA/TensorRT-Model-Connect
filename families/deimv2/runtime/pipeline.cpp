/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/deimv2/runtime/pipeline.h"

#include "families/deimv2/runtime/box_decode.h"
#include "families/deimv2/runtime/preprocess.h"

#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
namespace trtmc::deimv2 {
namespace {
const std::array<internal::ConfigField, 1> fields{
    {{"score_threshold", internal::ConfigKind::F64, 0.3, "Minimum focal probability"}}};
}
Pipeline::Pipeline(std::unique_ptr<ITrtModule> engine, int32_t queries, int32_t labels)
    : engine_(std::move(engine)), queries_(queries), labels_(labels) {
    if (!engine_ || !engine_->ok() || queries <= 0 || labels <= 0 ||
        !engine_->has_input("pixel_values") ||
        engine_->tensor_shape("pixel_values") != std::vector<int64_t>{1, 3, 640, 640} ||
        engine_->tensor_dtype("pixel_values") != DType::kFloat32)
        throw std::invalid_argument("deimv2 engine profile is invalid");
}
std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::IImageToBoxes>(*this, {fields.data(), fields.size()})};
}
internal::DetectedBoxesResult Pipeline::run(const internal::ImageToBoxesRequest& request,
                                            internal::ConfigView supplied) {
    internal::validate_config({fields.data(), fields.size()}, supplied);
    double threshold = .3;
    for (const auto& entry : supplied)
        threshold = internal::config_value_as<double>(entry.value);
    if (!std::isfinite(threshold) || threshold < 0 || threshold > 1)
        throw internal::ConfigError("deimv2 score_threshold must lie in [0,1]");
    const auto& image = request.image;
    if (image.height > std::numeric_limits<int32_t>::max() ||
        image.width > std::numeric_limits<int32_t>::max())
        throw std::invalid_argument("deimv2 image dimensions exceed the supported range");
    auto pixels = preprocess(image);
    const auto outputs =
        engine_->forward({{"pixel_values", {pixels.data(), {1, 3, 640, 640}, DType::kFloat32}}});
    auto data = [&](const char* name, const std::vector<int64_t>& shape) {
        const auto found = outputs.find(name);
        if (found == outputs.end() || !found->second.data ||
            found->second.dtype != DType::kFloat32 || found->second.shape != shape)
            throw std::runtime_error("deimv2 engine output is invalid");
        const auto* values = static_cast<const float*>(found->second.data);
        for (size_t index = 0; index < found->second.numel(); ++index)
            if (!std::isfinite(values[index]))
                throw std::runtime_error("deimv2 engine output is nonfinite");
        return values;
    };
    const auto* logits = data("logits", {1, queries_, labels_});
    const auto* boxes = data("boxes", {1, queries_, 4});
    internal::DetectedBoxesResult result;
    result.image_height = image.height;
    result.image_width = image.width;
    for (const auto& box : decode_boxes(logits, boxes, queries_, labels_, image.height, image.width,
                                        static_cast<float>(threshold)))
        result.boxes.push_back({box.x_min, box.y_min, box.x_max, box.y_max, box.score, box.label});
    return result;
}
} // namespace trtmc::deimv2
