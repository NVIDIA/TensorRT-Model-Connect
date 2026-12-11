/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once
#include "trtmc/internal/image.h"

#include <cmath>
#include <stdexcept>
#include <vector>
namespace trtmc::pp_ocrv5_det {
inline std::vector<float> preprocess(const internal::ImageView& image) {
    constexpr size_t area = 960 * 960;
    const bool bytes = image.format == internal::ImageFormat::UInt8;
    if (!image.data || image.height != 960 || image.width != 960 || image.channels != 3 ||
        (!bytes && image.format != internal::ImageFormat::Float32) ||
        image.byte_size != area * 3 * (bytes ? 1 : sizeof(float)))
        throw std::invalid_argument("pp_ocrv5_det requires exactly one 960x960 RGB image");
    const float means[]{0.406F, 0.456F, 0.485F}, stds[]{0.225F, 0.224F, 0.229F};
    std::vector<float> output(area * 3);
    for (size_t pixel = 0; pixel < area; ++pixel)
        for (size_t channel = 0; channel < 3; ++channel) {
            const auto source = 2 - channel;
            const auto offset = pixel * 3 + source;
            const float value = bytes ? static_cast<const uint8_t*>(image.data)[offset] / 255.0F
                                      : static_cast<const float*>(image.data)[offset];
            if (!std::isfinite(value) || value < 0 || value > 1)
                throw std::invalid_argument("pp_ocrv5_det float image must be finite in [0,1]");
            output[channel * area + pixel] = (value - means[source]) / stds[source];
        }
    return output;
}
} // namespace trtmc::pp_ocrv5_det
