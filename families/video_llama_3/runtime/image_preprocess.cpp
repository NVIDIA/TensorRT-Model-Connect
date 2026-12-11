/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/video_llama_3/runtime/image_preprocess.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
namespace trtmc::video_llama_3 {
void validate_video_llama_3_preprocess(const VideoLlama3PreprocessConfig& config) {
    if (config.input_image_h <= 0 || config.input_image_h != config.input_image_w ||
        config.image_mean != std::vector<float>{0.5F, 0.5F, 0.5F} ||
        config.image_std != std::vector<float>{0.5F, 0.5F, 0.5F})
        throw std::invalid_argument("video_llama_3 requires the checkpoint square RGB processor");
}
std::vector<float> preprocess_video_llama_3_image(const float* pixels, std::int32_t height,
                                                  std::int32_t width,
                                                  const VideoLlama3PreprocessConfig& config) {
    validate_video_llama_3_preprocess(config);
    if (!pixels || height != config.input_image_h || width != config.input_image_w)
        throw std::invalid_argument(
            "video_llama_3 supports only native-resolution single-canvas source images");
    const auto plane = static_cast<std::size_t>(height) * width;
    std::vector<float> output(plane * 3);
    for (std::size_t index = 0; index < plane; ++index) {
        for (std::size_t channel = 0; channel < 3; ++channel) {
            const auto value = pixels[index * 3 + channel];
            if (!std::isfinite(value))
                throw std::invalid_argument("video_llama_3 pixels must be finite");
            const auto quantized =
                static_cast<float>(std::lround(std::clamp(value, 0.0F, 1.0F) * 255.0F)) / 255.0F;
            output[channel * plane + index] =
                (quantized - config.image_mean[channel]) / config.image_std[channel];
        }
    }
    return output;
}
} // namespace trtmc::video_llama_3
