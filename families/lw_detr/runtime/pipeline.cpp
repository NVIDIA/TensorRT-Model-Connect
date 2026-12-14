/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/lw_detr/runtime/pipeline.h"

#include "families/lw_detr/runtime/box_decode.h"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace trtmc::lw_detr {
namespace {

Span<const float> checked_output(const TensorMap& outputs, const char* name,
                                 const std::vector<std::int64_t>& shape) {
    const auto found = outputs.find(name);
    if (found == outputs.end() || found->second.dtype != DType::kFloat32 ||
        found->second.shape != shape || found->second.data == nullptr)
        throw std::runtime_error(std::string("Incorrect LW-DETR engine output: ") + name);
    return {static_cast<const float*>(found->second.data), found->second.numel()};
}

} // namespace

Pipeline::Pipeline(std::unique_ptr<ITrtModule> model, PreprocessConfig preprocess_config,
                   std::int32_t queries, std::int32_t classes, float score_threshold,
                   std::int32_t top_k)
    : model_(std::move(model)), preprocess_config_(std::move(preprocess_config)), queries_(queries),
      classes_(classes), score_threshold_(score_threshold), top_k_(top_k) {
    validate_preprocess_config(preprocess_config_);
    if (!model_ || !model_->ok() || queries_ <= 0 || classes_ <= 0 || top_k_ <= 0 ||
        !std::isfinite(score_threshold_) || score_threshold_ < 0.F || score_threshold_ > 1.F)
        throw std::invalid_argument("Invalid LW-DETR engine or head configuration");

    const std::vector<std::int64_t> expected_input{1, 3, preprocess_config_.input_image_h,
                                                   preprocess_config_.input_image_w};
    if (model_->input_info().size() != 1 || model_->output_info().size() != 2 ||
        !model_->has_input("pixel_values") ||
        model_->tensor_dtype("pixel_values") != DType::kFloat32 ||
        model_->tensor_shape("pixel_values") != expected_input || !model_->has_output("logits") ||
        model_->tensor_dtype("logits") != DType::kFloat32 ||
        model_->tensor_shape("logits") != std::vector<std::int64_t>{1, queries_, classes_} ||
        !model_->has_output("pred_boxes") ||
        model_->tensor_dtype("pred_boxes") != DType::kFloat32 ||
        model_->tensor_shape("pred_boxes") != std::vector<std::int64_t>{1, queries_, 4})
        throw std::invalid_argument("Invalid LW-DETR engine I/O contract");

    const std::int32_t profiles = model_->optimization_profile_count();
    if (profiles < 0 || profiles > 1)
        throw std::invalid_argument("Invalid LW-DETR optimization profile count");
    if (profiles == 1) {
        const auto minimum =
            model_->input_profile_shape("pixel_values", 0, ProfileShapeSelector::kMin);
        const auto maximum =
            model_->input_profile_shape("pixel_values", 0, ProfileShapeSelector::kMax);
        if (minimum != expected_input || maximum != expected_input)
            throw std::invalid_argument("Invalid LW-DETR static image profile");
    }
}

internal::DetectedBoxesResult Pipeline::run(const internal::ImageToBoxesRequest& request,
                                            internal::ConfigView config) {
    if (!config.empty())
        throw internal::ConfigError("LW-DETR has no runtime configuration");
    const auto& image = request.image;
    constexpr auto kInt32Max = static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max());
    if (image.format != internal::ImageFormat::Float32 || image.channels != 3 ||
        image.data == nullptr || image.height == 0 || image.width == 0 ||
        image.height > kInt32Max || image.width > kInt32Max ||
        static_cast<std::size_t>(image.height) >
            std::numeric_limits<std::size_t>::max() / image.width / 3U / sizeof(float) ||
        image.byte_size !=
            static_cast<std::size_t>(image.height) * image.width * 3U * sizeof(float))
        throw std::invalid_argument("LW-DETR requires one contiguous float32 RGB image");
    return detect(static_cast<const float*>(image.data), static_cast<std::int32_t>(image.height),
                  static_cast<std::int32_t>(image.width));
}

internal::DetectedBoxesResult Pipeline::detect(const float* pixels, std::int32_t height,
                                               std::int32_t width) {
    auto values = preprocess_image(pixels, height, width, preprocess_config_);
    const Tensor input{values.data(),
                       {1, 3, preprocess_config_.input_image_h, preprocess_config_.input_image_w},
                       DType::kFloat32};
    const auto outputs = model_->forward({{"pixel_values", input}});
    const auto logits = checked_output(outputs, "logits", {1, queries_, classes_});
    const auto boxes = checked_output(outputs, "pred_boxes", {1, queries_, 4});
    internal::DetectedBoxesResult result;
    result.image_height = height;
    result.image_width = width;
    result.boxes =
        decode_boxes(logits, boxes, queries_, classes_, height, width, score_threshold_, top_k_);
    return result;
}

} // namespace trtmc::lw_detr
