/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/vipllava/runtime/image_preprocess.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
namespace trtmc::vipllava {
void validate_vipllava_preprocess(const VipLlavaPreprocessConfig& config) {
    if (config.input_image_h <= 0 || config.input_image_h != config.input_image_w ||
        config.image_mean != std::vector<float>{0.48145466F, 0.4578275F, 0.40821073F} ||
        config.image_std != std::vector<float>{0.26862954F, 0.26130258F, 0.27577711F})
        throw std::invalid_argument("vipllava requires the checkpoint square CLIP processor");
}
std::vector<float> preprocess_vipllava_image(const float* pixels, std::int32_t height,
                                             std::int32_t width,
                                             const VipLlavaPreprocessConfig& config) {
    validate_vipllava_preprocess(config);
    if (!pixels || height != config.input_image_h || width != config.input_image_w)
        throw std::invalid_argument(
            "vipllava supports only native-resolution single-canvas source images");
    const auto plane = static_cast<std::size_t>(height) * width;
    std::vector<float> output(plane * 3);
    for (std::size_t index = 0; index < plane; ++index) {
        for (std::size_t channel = 0; channel < 3; ++channel) {
            const auto value = pixels[index * 3 + channel];
            if (!std::isfinite(value))
                throw std::invalid_argument("vipllava pixels must be finite");
            const auto quantized =
                static_cast<float>(std::lround(std::clamp(value, 0.0F, 1.0F) * 255.0F)) / 255.0F;
            output[channel * plane + index] =
                (quantized - config.image_mean[channel]) / config.image_std[channel];
        }
    }
    return output;
}
} // namespace trtmc::vipllava
