/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/depth_anything/runtime/pipeline.h"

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
        throw std::runtime_error("depth_anything engine did not produce " + std::string(name));
    return found->second;
}

// Nearest-neighbour resample of the engine's square depth map back onto the
// caller's image, with the reference's convention (PyTorch's "nearest"): output
// position i takes source floor(i * source / target). The family owns this
// because it resized the input itself.
std::vector<float> resample(const float* source, int32_t source_h, int32_t source_w,
                            int32_t target_h, int32_t target_w) {
    const float scale_y = static_cast<float>(source_h) / static_cast<float>(target_h);
    const float scale_x = static_cast<float>(source_w) / static_cast<float>(target_w);
    std::vector<float> output(static_cast<std::size_t>(target_h) * target_w);
    for (int32_t y = 0; y < target_h; ++y) {
        const int32_t src_y = std::min(
            source_h - 1, static_cast<int32_t>(std::floor(static_cast<float>(y) * scale_y)));
        for (int32_t x = 0; x < target_w; ++x) {
            const int32_t src_x = std::min(
                source_w - 1, static_cast<int32_t>(std::floor(static_cast<float>(x) * scale_x)));
            output[static_cast<std::size_t>(y) * target_w + x] =
                source[static_cast<std::size_t>(src_y) * source_w + src_x];
        }
    }
    return output;
}

} // namespace

DepthAnythingPipeline::DepthAnythingPipeline(std::unique_ptr<ITrtModule> model,
                                             DepthAnythingPreprocessConfig preprocess_config)
    : model_(std::move(model)), preprocess_config_(std::move(preprocess_config)) {
    if (!model_ || !model_->ok())
        throw std::runtime_error("DepthAnythingPipeline: invalid model");
}

internal::RelativeDepthResult
DepthAnythingPipeline::run(const internal::ImageToRelativeDepthRequest& request,
                           internal::ConfigView config) {
    if (!config.empty())
        throw internal::ConfigError("depth_anything has no runtime configuration fields");
    const auto& source = request.image;
    auto pixel_values = preprocess_depth_anything_image(source, preprocess_config_);
    const auto height = static_cast<int32_t>(source.height);
    const auto width = static_cast<int32_t>(source.width);

    Tensor image;
    image.data = pixel_values.data();
    image.shape = {1, 3, preprocess_config_.input_image_h, preprocess_config_.input_image_w};
    image.dtype = DType::kFloat32;

    auto outputs = model_->forward({{"pixel_values", image}});
    const Tensor& depth = require_output(outputs, "predicted_depth");
    if (!depth.data || depth.dtype != DType::kFloat32 ||
        depth.shape != std::vector<int64_t>{1, 1, preprocess_config_.input_image_h,
                                            preprocess_config_.input_image_w})
        throw std::runtime_error(
            "depth_anything expected a float32 depth plane on its engine input grid");

    return {{resample(static_cast<const float*>(depth.data), preprocess_config_.input_image_h,
                      preprocess_config_.input_image_w, height, width),
             source.height, source.width}};
}

} // namespace trtmc
