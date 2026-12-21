/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/prompt_depth_anything/runtime/pipeline.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace trtmc {
namespace {

const Tensor& require_output(const std::unordered_map<std::string, Tensor>& outputs,
                             const char* name) {
    const auto found = outputs.find(name);
    if (found == outputs.end())
        throw std::runtime_error("prompt_depth_anything engine did not produce " +
                                 std::string(name));
    return found->second;
}

} // namespace

PromptDepthAnythingPipeline::PromptDepthAnythingPipeline(
    std::unique_ptr<ITrtModule> model,
    prompt_depth_anything::PromptDepthAnythingPreprocessConfig preprocess_config)
    : model_(std::move(model)), preprocess_config_(std::move(preprocess_config)) {
    if (!model_ || !model_->ok())
        throw std::runtime_error("PromptDepthAnythingPipeline: invalid model");
}

MonocularDepthResult PromptDepthAnythingPipeline::estimate_depth(const float* pixels,
                                                                 int32_t height, int32_t width) {
    auto pixel_values = prompt_depth_anything::preprocess_prompt_depth_anything_image(
        pixels, height, width, preprocess_config_);

    Tensor image;
    image.data = pixel_values.data();
    image.shape = {1, 3, preprocess_config_.input_image_h, preprocess_config_.input_image_w};
    image.dtype = DType::kFloat32;

    auto outputs = model_->forward({{"pixel_values", image}});
    const Tensor& depth = require_output(outputs, "predicted_depth");
    if (!depth.data || depth.dtype != DType::kFloat32 ||
        depth.shape != std::vector<std::int64_t>{1, 1, preprocess_config_.input_image_h,
                                                 preprocess_config_.input_image_w})
        throw std::runtime_error("prompt_depth_anything engine output has unexpected rank");

    const auto source_h = static_cast<int32_t>(depth.shape[depth.shape.size() - 2]);
    const auto source_w = static_cast<int32_t>(depth.shape[depth.shape.size() - 1]);
    if (source_h <= 0 || source_w <= 0)
        throw std::runtime_error("prompt_depth_anything engine output has unexpected shape");

    MonocularDepthResult result;
    result.height = height;
    result.width = width;
    result.depth = prompt_depth_anything::resize_prompt_depth(static_cast<const float*>(depth.data),
                                                              source_h, source_w, height, width);
    return result;
}

} // namespace trtmc
