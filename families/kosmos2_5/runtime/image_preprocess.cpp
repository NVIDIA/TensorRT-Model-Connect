/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/kosmos2_5/runtime/image_preprocess.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
namespace trtmc::kosmos2_5 {
void validate_kosmos2_5_preprocess(const Kosmos2_5PreprocessConfig& config) {
    if (config.input_image_h != 1024 || config.input_image_w != 1024)
        throw std::invalid_argument("kosmos2_5 requires the 4096-patch document grid");
}
std::vector<float> preprocess_kosmos2_5_image(const float* pixels, std::int32_t height,
                                              std::int32_t width,
                                              const Kosmos2_5PreprocessConfig& config) {
    validate_kosmos2_5_preprocess(config);
    if (!pixels || height != 1024 || width != 1024)
        throw std::invalid_argument("kosmos2_5 supports only 1024x1024 source images");
    const auto plane = static_cast<std::size_t>(height) * width;
    const auto count = plane * 3;
    std::vector<float> quantized(count);
    double sum = 0;
    for (std::size_t index = 0; index < count; ++index) {
        const auto value = pixels[index];
        if (!std::isfinite(value))
            throw std::invalid_argument("kosmos2_5 pixels must be finite");
        quantized[index] = static_cast<float>(std::lround(std::clamp(value, 0.0F, 1.0F) * 255.0F));
        sum += quantized[index];
    }
    const float mean = static_cast<float>(sum / count);
    double squared = 0;
    for (const auto value : quantized) {
        const double delta = static_cast<double>(value) - mean;
        squared += delta * delta;
    }
    const float deviation =
        std::max(static_cast<float>(std::sqrt(squared / count)),
                 static_cast<float>(1.0 / std::sqrt(static_cast<double>(count))));
    std::vector<float> output(count);
    for (std::size_t index = 0; index < plane; ++index)
        for (std::size_t channel = 0; channel < 3; ++channel)
            output[channel * plane + index] = (quantized[index * 3 + channel] - mean) / deviation;
    return output;
}
} // namespace trtmc::kosmos2_5
