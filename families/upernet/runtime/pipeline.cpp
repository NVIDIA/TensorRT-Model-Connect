/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/upernet/runtime/pipeline.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace trtmc::upernet {

Pipeline::Pipeline(std::unique_ptr<ITrtModule> module, Config config)
    : module_(std::move(module)), config_(std::move(config)) {
    if (!module_ || !module_->ok() || config_.num_classes <= 1 ||
        config_.preprocessing.input_image_h <= 0 || config_.preprocessing.input_image_w <= 0)
        throw std::invalid_argument("upernet invalid module or segmentation geometry");
}

SegmentResult Pipeline::segment(const float* pixels, std::int32_t height, std::int32_t width) {
    const std::lock_guard<std::mutex> lock(segmentation_mutex_);
    if (!pixels || height <= 0 || width <= 0 || height > 8192 || width > 8192)
        throw std::invalid_argument(
            "upernet requires a nonempty RGB image with dimensions at most 8192");
    const auto count = static_cast<std::size_t>(height) * width * 3;
    if (!std::all_of(pixels, pixels + count,
                     [](float x) { return std::isfinite(x) && x >= 0 && x <= 1; }))
        throw std::invalid_argument("upernet requires finite RGB pixels in [0, 1]");
    const auto& pp = config_.preprocessing;
    auto values = preprocess_upernet_image(pixels, height, width, pp);
    Tensor input;
    input.data = values.data();
    input.shape = {1, 3, pp.input_image_h, pp.input_image_w};
    input.dtype = DType::kFloat32;
    const auto output = module_->forward({{"pixel_values", input}});
    const auto found = output.find("logits");
    const std::vector<std::int64_t> expected{1, config_.num_classes, pp.input_image_h,
                                             pp.input_image_w};
    if (found == output.end() || found->second.shape != expected ||
        found->second.dtype != DType::kFloat32 || !found->second.data)
        throw std::runtime_error("upernet invalid engine logits");
    const auto* logits = static_cast<const float*>(found->second.data);
    if (!std::all_of(logits, logits + found->second.numel(),
                     [](float x) { return std::isfinite(x); }))
        throw std::runtime_error("upernet nonfinite engine logits");
    SegmentResult result;
    result.height = height;
    result.width = width;
    result.mask.resize(static_cast<std::size_t>(height) * width);
    const auto plane = static_cast<std::size_t>(pp.input_image_h) * pp.input_image_w;
    const float scale_y = static_cast<float>(pp.input_image_h) / height;
    const float scale_x = static_cast<float>(pp.input_image_w) / width;
    for (std::int32_t y = 0; y < height; ++y) {
        const float source_y = std::max(0.0F, scale_y * (y + 0.5F) - 0.5F);
        const auto top = static_cast<std::int32_t>(source_y);
        const auto bottom = std::min(top + 1, pp.input_image_h - 1);
        const float dy = source_y - top;
        for (std::int32_t x = 0; x < width; ++x) {
            const float source_x = std::max(0.0F, scale_x * (x + 0.5F) - 0.5F);
            const auto left = static_cast<std::int32_t>(source_x);
            const auto right = std::min(left + 1, pp.input_image_w - 1);
            const float dx = source_x - left;
            float best = -std::numeric_limits<float>::infinity();
            std::int32_t label = 0;
            for (std::int32_t channel = 0; channel < config_.num_classes; ++channel) {
                const auto* data = logits + channel * plane;
                const float upper = (1 - dx) * data[top * pp.input_image_w + left] +
                                    dx * data[top * pp.input_image_w + right];
                const float lower = (1 - dx) * data[bottom * pp.input_image_w + left] +
                                    dx * data[bottom * pp.input_image_w + right];
                const float score = (1 - dy) * upper + dy * lower;
                if (score > best) {
                    best = score;
                    label = channel;
                }
            }
            result.mask[static_cast<std::size_t>(y) * width + x] = label;
        }
    }
    return result;
}

} // namespace trtmc::upernet
