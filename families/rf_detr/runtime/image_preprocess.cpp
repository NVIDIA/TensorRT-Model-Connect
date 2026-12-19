/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/rf_detr/runtime/image_preprocess.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
namespace trtmc::rf_detr {
void validate_rf_detr_preprocess(const RfDetrPreprocessConfig& config) {
    if (config.input_image_h <= 0 || config.input_image_h != config.input_image_w ||
        config.image_mean != std::vector<double>{0.485, 0.456, 0.406} ||
        config.image_std != std::vector<double>{0.229, 0.224, 0.225})
        throw std::invalid_argument("rf_detr requires the checkpoint square ImageNet processor");
}
std::vector<float> preprocess_rf_detr_image(const float* pixels, std::int32_t height,
                                            std::int32_t width,
                                            const RfDetrPreprocessConfig& config) {
    validate_rf_detr_preprocess(config);
    if (!pixels || height != config.input_image_h || width != config.input_image_w)
        throw std::invalid_argument(
            "rf_detr supports only native-resolution single-canvas source images");
    const auto plane = static_cast<std::size_t>(height) * width;
    std::vector<float> output(plane * 3);
    for (std::size_t index = 0; index < plane; ++index) {
        for (std::size_t channel = 0; channel < 3; ++channel) {
            const auto value = pixels[index * 3 + channel];
            if (!std::isfinite(value))
                throw std::invalid_argument("rf_detr pixels must be finite");
            const auto quantized =
                static_cast<float>(std::lround(std::clamp(value, 0.0F, 1.0F) * 255.0F));
            output[channel * plane + index] =
                (quantized - static_cast<float>(config.image_mean[channel] * 255.0)) /
                static_cast<float>(config.image_std[channel] * 255.0);
        }
    }
    return output;
}
} // namespace trtmc::rf_detr
