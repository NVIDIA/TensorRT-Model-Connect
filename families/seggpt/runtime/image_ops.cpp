/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/seggpt/runtime/image_ops.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>

namespace trtmc::seggpt {
namespace {

// Pillow's 8-bit resampling: coefficients in double, normalized to 22-bit fixed point, accumulated
// in int from a half-unit rounding offset and clipped to [0, 255]. Adapted from Pillow
// src/libImaging/Resample.c (precompute_coeffs, normalize_coeffs_8bpc, ImagingResampleInner); see
// NOTICE.
constexpr int kPrecisionBits = 32 - 8 - 2;

struct Taps {
    std::vector<std::int32_t> first;
    std::vector<std::int32_t> count;
    std::vector<std::int32_t> weights; // [output][max_taps]
    std::int32_t max_taps{0};
};

double bicubic_filter(double x) {
    if (x < 0.0)
        x = -x;
    constexpr double a = -0.5;
    if (x < 1.0)
        return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
    if (x < 2.0)
        return ((a * x - 5.0 * a) * x + 8.0 * a) * x - 4.0 * a;
    return 0.0;
}

Taps bicubic_taps(std::int32_t input_size, std::int32_t output_size) {
    const double scale = static_cast<double>(static_cast<float>(input_size)) / output_size;
    const double filter_scale = std::max(scale, 1.0);
    const double support = 2.0 * filter_scale;
    Taps taps;
    taps.max_taps = static_cast<std::int32_t>(std::ceil(support)) * 2 + 1;
    taps.first.resize(static_cast<std::size_t>(output_size));
    taps.count.resize(static_cast<std::size_t>(output_size));
    taps.weights.assign(static_cast<std::size_t>(output_size) * taps.max_taps, 0);
    const double inverse_filter_scale = 1.0 / filter_scale;
    std::vector<double> raw(static_cast<std::size_t>(taps.max_taps));
    for (std::int32_t index = 0; index < output_size; ++index) {
        const double center = (index + 0.5) * scale;
        const auto first = std::max(static_cast<std::int32_t>(center - support + 0.5), 0);
        const auto end = std::min(static_cast<std::int32_t>(center + support + 0.5), input_size);
        const auto count = end - first;
        double total = 0.0;
        for (std::int32_t tap = 0; tap < count; ++tap) {
            raw[static_cast<std::size_t>(tap)] =
                bicubic_filter((tap + first - center + 0.5) * inverse_filter_scale);
            total += raw[static_cast<std::size_t>(tap)];
        }
        auto* weights = taps.weights.data() + static_cast<std::size_t>(index) * taps.max_taps;
        for (std::int32_t tap = 0; tap < count; ++tap) {
            const double value = total != 0.0 ? raw[static_cast<std::size_t>(tap)] / total : 0.0;
            weights[tap] = static_cast<std::int32_t>(std::round(value * (1 << kPrecisionBits)));
        }
        taps.first[static_cast<std::size_t>(index)] = first;
        taps.count[static_cast<std::size_t>(index)] = count;
    }
    return taps;
}

std::uint8_t clip8(std::int32_t value) {
    return static_cast<std::uint8_t>(std::clamp(value >> kPrecisionBits, 0, 255));
}

// One pass along rows (horizontal) or columns (vertical) of an HWC RGB image.
std::vector<std::uint8_t> resample_horizontal(const std::vector<std::uint8_t>& input,
                                              std::int32_t height, std::int32_t width,
                                              std::int32_t out_width) {
    const auto taps = bicubic_taps(width, out_width);
    std::vector<std::uint8_t> output(static_cast<std::size_t>(height) * out_width * 3);
    for (std::int32_t y = 0; y < height; ++y) {
        const auto* row = input.data() + static_cast<std::size_t>(y) * width * 3;
        auto* out = output.data() + static_cast<std::size_t>(y) * out_width * 3;
        for (std::int32_t x = 0; x < out_width; ++x) {
            const auto first = taps.first[static_cast<std::size_t>(x)];
            const auto count = taps.count[static_cast<std::size_t>(x)];
            const auto* weights = taps.weights.data() + static_cast<std::size_t>(x) * taps.max_taps;
            for (int channel = 0; channel < 3; ++channel) {
                std::int32_t sum = 1 << (kPrecisionBits - 1);
                for (std::int32_t tap = 0; tap < count; ++tap)
                    sum += row[static_cast<std::size_t>(first + tap) * 3 + channel] * weights[tap];
                out[static_cast<std::size_t>(x) * 3 + channel] = clip8(sum);
            }
        }
    }
    return output;
}

std::vector<std::uint8_t> resample_vertical(const std::vector<std::uint8_t>& input,
                                            std::int32_t height, std::int32_t width,
                                            std::int32_t out_height) {
    const auto taps = bicubic_taps(height, out_height);
    const auto stride = static_cast<std::size_t>(width) * 3;
    std::vector<std::uint8_t> output(static_cast<std::size_t>(out_height) * stride);
    for (std::int32_t y = 0; y < out_height; ++y) {
        const auto first = taps.first[static_cast<std::size_t>(y)];
        const auto count = taps.count[static_cast<std::size_t>(y)];
        const auto* weights = taps.weights.data() + static_cast<std::size_t>(y) * taps.max_taps;
        auto* out = output.data() + static_cast<std::size_t>(y) * stride;
        for (std::size_t column = 0; column < stride; ++column) {
            std::int32_t sum = 1 << (kPrecisionBits - 1);
            for (std::int32_t tap = 0; tap < count; ++tap)
                sum +=
                    input[static_cast<std::size_t>(first + tap) * stride + column] * weights[tap];
            out[column] = clip8(sum);
        }
    }
    return output;
}

void require_extent(std::int32_t height, std::int32_t width, const char* what) {
    if (height <= 0 || width <= 0 || height > 8192 || width > 8192)
        throw std::invalid_argument(std::string("SegGPT ") + what +
                                    " must be between 1 and 8192 pixels per axis");
}

} // namespace

std::vector<std::uint8_t> resize_bicubic_rgb8(const std::uint8_t* pixels, std::int32_t height,
                                              std::int32_t width, std::int32_t out_height,
                                              std::int32_t out_width) {
    require_extent(height, width, "source image");
    require_extent(out_height, out_width, "resize target");
    if (pixels == nullptr)
        throw std::invalid_argument("SegGPT source image is null");
    std::vector<std::uint8_t> image(pixels, pixels + static_cast<std::size_t>(height) * width * 3);
    const bool horizontal = out_width != width;
    const bool vertical = out_height != height;
    // Pillow 13 runs the vertical pass first when the height shrinks by more than twice the width's
    // reduction.
    const bool horizontal_first =
        !((height - out_height) > 0 && (height - out_height) > (width - out_width) * 2);
    if (horizontal_first) {
        if (horizontal)
            image = resample_horizontal(image, height, width, out_width);
        if (vertical)
            image = resample_vertical(image, height, out_width, out_height);
    } else {
        if (vertical)
            image = resample_vertical(image, height, width, out_height);
        if (horizontal)
            image = resample_horizontal(image, out_height, width, out_width);
    }
    return image;
}

std::vector<std::int32_t> exemplar_nearest_indices(std::int32_t input_size,
                                                   std::int32_t output_size) {
    require_extent(input_size, output_size, "exemplar mask axis");
    std::vector<std::int32_t> indices(output_size);
    // Pillow advances the center coordinate by repeated double-precision additions.
    const double scale = static_cast<double>(input_size) / output_size;
    double center = 0.5 * scale;
    for (auto& index : indices) {
        index = static_cast<std::int32_t>(center);
        center += scale;
    }
    return indices;
}

std::vector<std::int32_t> segmentation_nearest_indices(std::int32_t input_size,
                                                       std::int32_t output_size) {
    require_extent(input_size, output_size, "segmentation mask axis");
    std::vector<std::int32_t> indices(output_size);
    // The reference uses a float32 ratio and product before truncating to a source index.
    const float scale = static_cast<float>(input_size) / static_cast<float>(output_size);
    for (std::int32_t i = 0; i < output_size; ++i) {
        const float position = static_cast<float>(i) * scale;
        indices[i] = std::min(static_cast<std::int32_t>(position), input_size - 1);
    }
    return indices;
}

} // namespace trtmc::seggpt
