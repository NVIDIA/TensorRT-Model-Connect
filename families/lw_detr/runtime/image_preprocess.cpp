/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/lw_detr/runtime/image_preprocess.h"

#define STB_IMAGE_RESIZE_STATIC
#define STB_IMAGE_RESIZE_IMPLEMENTATION
#include "stb_image_resize2.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace trtmc::lw_detr {

void validate_preprocess_config(const PreprocessConfig& config) {
    constexpr std::int32_t kMaxImageEdge = 4096;
    if (config.input_image_h <= 0 || config.input_image_w <= 0 ||
        config.input_image_h > kMaxImageEdge || config.input_image_w > kMaxImageEdge)
        throw std::invalid_argument("LW-DETR input dimensions must be in [1, 4096]");
    if (config.image_mean.size() != 3 || config.image_std.size() != 3)
        throw std::invalid_argument("LW-DETR image mean/std must contain three channels");
    for (std::size_t channel = 0; channel < 3; ++channel) {
        const float mean = config.image_mean[channel];
        const float stddev = config.image_std[channel];
        if (!std::isfinite(mean) || !std::isfinite(stddev) || stddev <= 0.F ||
            !std::isfinite((0.F - mean) / stddev) || !std::isfinite((1.F - mean) / stddev))
            throw std::invalid_argument("LW-DETR normalization is invalid in float32");
    }
}

std::vector<float> preprocess_image(const float* image_pixels, std::int32_t image_height,
                                    std::int32_t image_width, const PreprocessConfig& config) {
    if (image_pixels == nullptr || image_height <= 0 || image_width <= 0)
        throw std::invalid_argument("LW-DETR source image must be non-empty");
    validate_preprocess_config(config);

    constexpr auto kMaxRowPixels =
        static_cast<std::size_t>(std::numeric_limits<int>::max()) / (3U * sizeof(float));
    if (static_cast<std::size_t>(image_width) > kMaxRowPixels ||
        static_cast<std::size_t>(config.input_image_w) > kMaxRowPixels)
        throw std::invalid_argument("LW-DETR image row exceeds the resize library limit");

    const auto src_h = static_cast<std::size_t>(image_height);
    const auto src_w = static_cast<std::size_t>(image_width);
    if (src_h > std::numeric_limits<std::size_t>::max() / src_w / 3U / sizeof(float))
        throw std::invalid_argument("LW-DETR image size overflows host storage");
    const std::size_t count = src_h * src_w * 3U;
    if (std::any_of(image_pixels, image_pixels + count, [](float value) {
            return !std::isfinite(value) || value < 0.F || value > 1.F;
        }))
        throw std::invalid_argument("LW-DETR RGB pixels must be finite and within [0, 1]");

    const std::int32_t out_h = config.input_image_h;
    const std::int32_t out_w = config.input_image_w;
    std::vector<float> resized;
    const float* source = image_pixels;
    if (image_height != out_h || image_width != out_w) {
        resized.resize(static_cast<std::size_t>(out_h) * static_cast<std::size_t>(out_w) * 3U);
        if (stbir_resize(image_pixels, image_width, image_height,
                         image_width * 3 * static_cast<int32_t>(sizeof(float)), resized.data(),
                         out_w, out_h, out_w * 3 * static_cast<int32_t>(sizeof(float)), STBIR_RGB,
                         STBIR_TYPE_FLOAT, STBIR_EDGE_CLAMP, STBIR_FILTER_TRIANGLE) == nullptr)
            throw std::runtime_error("Failed to resize LW-DETR input image");
        source = resized.data();
    }

    const auto plane = static_cast<std::size_t>(out_h) * static_cast<std::size_t>(out_w);
    std::vector<float> pixel_values(3U * plane);
    const float mean0 = config.image_mean[0];
    const float mean1 = config.image_mean[1];
    const float mean2 = config.image_mean[2];
    const float std0 = config.image_std[0];
    const float std1 = config.image_std[1];
    const float std2 = config.image_std[2];
    for (std::size_t idx = 0; idx < plane; ++idx) {
        const std::size_t base = idx * 3U;
        pixel_values[idx] = (source[base] - mean0) / std0;
        pixel_values[plane + idx] = (source[base + 1U] - mean1) / std1;
        pixel_values[2U * plane + idx] = (source[base + 2U] - mean2) / std2;
    }
    return pixel_values;
}

} // namespace trtmc::lw_detr
