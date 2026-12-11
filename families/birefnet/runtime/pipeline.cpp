/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/birefnet/runtime/pipeline.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>

namespace trtmc {
namespace {

const Tensor& require_output(const std::unordered_map<std::string, Tensor>& outputs,
                             const char* name) {
    const auto found = outputs.find(name);
    if (found == outputs.end())
        throw std::runtime_error("birefnet engine did not produce " + std::string(name));
    return found->second;
}

} // namespace

BiRefNetSegmentationPipeline::BiRefNetSegmentationPipeline(std::unique_ptr<ITrtModule> model,
                                                           BiRefNetRuntimeConfig config)
    : model_(std::move(model)), config_(std::move(config)) {
    if (!model_ || !model_->ok())
        throw std::runtime_error("BiRefNetSegmentationPipeline: engine failed to load");
}

internal::SemanticSegmentationResult
BiRefNetSegmentationPipeline::run(const internal::ImageToSemanticSegmentationRequest& request,
                                  internal::ConfigView config) {
    if (!config.empty())
        throw internal::ConfigError("birefnet has no run-time configuration fields");
    const auto& image = request.image;
    const auto limit = std::numeric_limits<std::int32_t>::max();
    if (!image.data || image.format != internal::ImageFormat::Float32 || image.channels != 3 ||
        image.height == 0 || image.width == 0 || image.height > limit || image.width > limit ||
        image.height > std::numeric_limits<std::size_t>::max() / image.width / 3 / sizeof(float) ||
        image.byte_size != static_cast<std::size_t>(image.height) * image.width * 3 * sizeof(float))
        throw std::invalid_argument("birefnet requires a contiguous float32 RGB image");
    const auto* pixels = static_cast<const float*>(image.data);
    if (!std::all_of(pixels, pixels + image.byte_size / sizeof(float),
                     [](float value) { return value >= 0.0F && value <= 1.0F; }))
        throw std::invalid_argument("birefnet requires RGB channels in [0, 1]");
    const auto height = static_cast<std::int32_t>(image.height);
    const auto width = static_cast<std::int32_t>(image.width);
    auto prepared = preprocess_birefnet_image(pixels, height, width, config_.preprocess);

    Tensor input;
    input.data = prepared.data();
    input.shape = {1, 3, config_.preprocess.input_image_h, config_.preprocess.input_image_w};
    input.dtype = DType::kFloat32;
    auto outputs = model_->forward({{"pixel_values", input}});
    const Tensor& logits = require_output(outputs, "logits");

    if (logits.dtype != DType::kFloat32 || !logits.data ||
        logits.shape != std::vector<std::int64_t>{1, 1, config_.preprocess.input_image_h,
                                                  config_.preprocess.input_image_w})
        throw std::runtime_error("birefnet engine returned an invalid logits tensor");

    internal::SemanticSegmentationResult result;
    result.class_ids = {0, 1};
    result.class_names = {"background", "foreground"};
    result.background_label = 0;
    result.height = height;
    result.width = width;
    // The network runs on its own square; the mask is returned at the source
    // resolution, so the caller never sees the resize.
    result.labels =
        mask_from_logits(static_cast<const float*>(logits.data), config_.preprocess.input_image_h,
                         config_.preprocess.input_image_w, height, width, config_.mask_threshold);
    return result;
}

} // namespace trtmc
