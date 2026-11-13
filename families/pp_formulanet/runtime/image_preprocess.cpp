/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/pp_formulanet/runtime/image_preprocess.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
namespace trtmc::pp_formulanet {
void validate_pp_formulanet_preprocess(const PPFormulaNetPreprocessConfig& config) {
    if (config.input_image_h <= 0 || config.input_image_h != config.input_image_w ||
        config.image_mean != std::vector<double>{0.7931, 0.7931, 0.7931} ||
        config.image_std != std::vector<double>{0.1738, 0.1738, 0.1738})
        throw std::invalid_argument(
            "pp_formulanet requires the checkpoint square formula image processor");
}
std::vector<float> preprocess_pp_formulanet_image(const float* pixels, std::int32_t height,
                                                  std::int32_t width,
                                                  const PPFormulaNetPreprocessConfig& config) {
    validate_pp_formulanet_preprocess(config);
    if (!pixels || height != config.input_image_h || width != config.input_image_w)
        throw std::invalid_argument(
            "pp_formulanet supports only native-resolution single-canvas source images");
    // The supported native-size path requires the published margin crop to
    // preserve the full canvas. Detect other bounds and reject before inference.
    const auto count = static_cast<std::size_t>(height) * width;
    std::vector<unsigned char> gray(count);
    unsigned char low = 255, high = 0;
    for (std::size_t index = 0; index < count; ++index) {
        float rgb[3];
        for (std::size_t c = 0; c < 3; ++c) {
            const auto value = pixels[index * 3 + c];
            if (!std::isfinite(value))
                throw std::invalid_argument("pp_formulanet pixels must be finite");
            rgb[c] = static_cast<float>(std::lround(std::clamp(value, 0.0F, 1.0F) * 255.0F));
        }
        gray[index] =
            static_cast<unsigned char>(0.2989F * rgb[0] + 0.587F * rgb[1] + 0.114F * rgb[2]);
        low = std::min(low, gray[index]);
        high = std::max(high, gray[index]);
    }
    if (low != high) {
        std::int32_t min_x = width, min_y = height, max_x = -1, max_y = -1;
        for (std::int32_t y = 0; y < height; ++y) {
            for (std::int32_t x = 0; x < width; ++x) {
                const auto value = gray[static_cast<std::size_t>(y) * width + x];
                if (static_cast<float>(value - low) / (high - low) * 255.0F < 200.0F) {
                    min_x = std::min(min_x, x);
                    max_x = std::max(max_x, x);
                    min_y = std::min(min_y, y);
                    max_y = std::max(max_y, y);
                }
            }
        }
        if (min_x != 0 || min_y != 0 || max_x != width - 1 || max_y != height - 1)
            throw std::invalid_argument("pp_formulanet requires a native-size image whose "
                                        "foreground bounds span the canvas");
    }
    const auto plane = static_cast<std::size_t>(height) * width;
    std::vector<float> output(plane * 3);
    for (std::size_t index = 0; index < plane; ++index) {
        for (std::size_t channel = 0; channel < 3; ++channel) {
            const auto value = pixels[index * 3 + channel];
            if (!std::isfinite(value))
                throw std::invalid_argument("pp_formulanet pixels must be finite");
            const auto quantized =
                static_cast<float>(std::lround(std::clamp(value, 0.0F, 1.0F) * 255.0F));
            output[channel * plane + index] =
                (quantized - static_cast<float>(config.image_mean[channel] * 255.0)) /
                static_cast<float>(config.image_std[channel] * 255.0);
        }
    }
    return output;
}
} // namespace trtmc::pp_formulanet
