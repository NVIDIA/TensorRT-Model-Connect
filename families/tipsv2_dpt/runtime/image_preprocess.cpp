/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/tipsv2_dpt/runtime/image_preprocess.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
namespace trtmc::tipsv2_dpt {
void validate_tipsv2_dpt_preprocess(const Tipsv2DptPreprocessConfig& config) {
    if (config.input_image_h <= 0 || config.input_image_h != config.input_image_w ||
        config.image_mean != std::vector<float>{0.0F, 0.0F, 0.0F} ||
        config.image_std != std::vector<float>{1.0F, 1.0F, 1.0F})
        throw std::invalid_argument("tipsv2_dpt requires the checkpoint square raw RGB processor");
}
std::vector<float> preprocess_tipsv2_dpt_image(const float* pixels, std::int32_t height,
                                               std::int32_t width,
                                               const Tipsv2DptPreprocessConfig& config) {
    validate_tipsv2_dpt_preprocess(config);
    if (!pixels || height != config.input_image_h || width != config.input_image_w)
        throw std::invalid_argument(
            "tipsv2_dpt supports only native-resolution single-canvas source images");
    const auto plane = static_cast<std::size_t>(height) * width;
    std::vector<float> output(plane * 3);
    for (std::size_t index = 0; index < plane; ++index) {
        for (std::size_t channel = 0; channel < 3; ++channel) {
            const auto value = pixels[index * 3 + channel];
            if (!std::isfinite(value))
                throw std::invalid_argument("tipsv2_dpt pixels must be finite");
            const auto quantized =
                static_cast<float>(std::lround(std::clamp(value, 0.0F, 1.0F) * 255.0F)) / 255.0F;
            output[channel * plane + index] =
                (quantized - config.image_mean[channel]) / config.image_std[channel];
        }
    }
    return output;
}
} // namespace trtmc::tipsv2_dpt
