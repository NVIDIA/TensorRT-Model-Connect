/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/donut/runtime/image_preprocess.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace trtmc::donut {
namespace {

using ByteImage = std::vector<std::uint8_t>;
constexpr std::int64_t kCoefficientScale = std::int64_t{1} << 22;

struct Span {
    std::uint32_t first;
    std::vector<std::int32_t> coefficients;
};

double sinc(double x) {
    if (x == 0.0)
        return 1.0;
    constexpr double pi = 3.14159265358979323846;
    const double angle = x * pi;
    return std::sin(angle) / angle;
}

Span lanczos_span(std::uint32_t coordinate, std::uint32_t input, std::uint32_t output) {
    const double scale = static_cast<double>(input) / output;
    const double filter_scale = std::max(scale, 1.0);
    const double support = 3.0 * filter_scale;
    const double inverse_scale = 1.0 / filter_scale;
    const double center = (static_cast<double>(coordinate) + 0.5) * scale;
    const auto first =
        std::clamp<std::int64_t>(static_cast<std::int64_t>(center - support + 0.5), 0, input);
    const auto end =
        std::clamp<std::int64_t>(static_cast<std::int64_t>(center + support + 0.5), 0, input);
    Span span{static_cast<std::uint32_t>(first), {}};
    std::vector<double> weights;
    weights.reserve(static_cast<std::size_t>(end - first));
    double total = 0.0;
    for (auto tap = first; tap < end; ++tap) {
        const double distance = std::abs((static_cast<double>(tap) - center + 0.5) * inverse_scale);
        const double weight = distance < 3.0 ? sinc(distance) * sinc(distance / 3.0) : 0.0;
        weights.push_back(weight);
        total += weight;
    }
    if (total <= 0.0)
        throw std::runtime_error("Donut Lanczos resize has empty support");
    span.coefficients.reserve(weights.size());
    for (const double weight : weights)
        span.coefficients.push_back(
            static_cast<std::int32_t>(std::lround(weight / total * kCoefficientScale)));
    return span;
}

// Each pass rounds to bytes. Two passes with a single final rounding produce
// different pixels at antialiased document edges.
ByteImage resize_axis(const ByteImage& source, std::uint32_t height, std::uint32_t width,
                      std::uint32_t target, bool vertical) {
    const auto input_axis = vertical ? height : width;
    const auto output_h = vertical ? target : height;
    const auto output_w = vertical ? width : target;
    const std::size_t stride = vertical ? std::size_t{3} * width : 3;
    ByteImage result(static_cast<std::size_t>(output_h) * output_w * 3);
    const auto lines = vertical ? width : height;
    for (std::uint32_t index = 0; index < target; ++index) {
        const auto span = lanczos_span(index, input_axis, target);
        for (std::uint32_t line = 0; line < lines; ++line) {
            const auto source_pixel = vertical
                                          ? static_cast<std::size_t>(span.first) * width + line
                                          : static_cast<std::size_t>(line) * width + span.first;
            const auto output_pixel = vertical ? static_cast<std::size_t>(index) * output_w + line
                                               : static_cast<std::size_t>(line) * output_w + index;
            for (std::size_t c = 0; c < 3; ++c) {
                std::int64_t sum = kCoefficientScale / 2;
                for (std::size_t tap = 0; tap < span.coefficients.size(); ++tap)
                    sum += static_cast<std::int64_t>(source[3 * source_pixel + c + tap * stride]) *
                           span.coefficients[tap];
                result[3 * output_pixel + c] = static_cast<std::uint8_t>(
                    std::clamp<std::int64_t>(sum / kCoefficientScale, 0, 255));
            }
        }
    }
    return result;
}

} // namespace

std::vector<float> preprocess_image(const float* pixels, std::uint32_t height, std::uint32_t width,
                                    std::uint32_t output_height, std::uint32_t output_width) {
    if (pixels == nullptr || height == 0 || width == 0 || output_height == 0 || output_width == 0)
        throw std::invalid_argument("Donut requires nonempty image dimensions and RGB data");
    if (static_cast<std::uint64_t>(height) * width > kMaxPixels ||
        static_cast<std::uint64_t>(height) * output_width > kMaxPixels ||
        static_cast<std::uint64_t>(width) * output_height > kMaxPixels ||
        static_cast<std::uint64_t>(output_height) * output_width > kMaxPixels)
        throw std::invalid_argument("Donut image dimensions exceed its resize limit");

    ByteImage bytes(static_cast<std::size_t>(height) * width * 3);
    std::transform(pixels, pixels + bytes.size(), bytes.begin(), [](float value) {
        if (!std::isfinite(value) || value < 0.0F || value > 1.0F)
            throw std::invalid_argument("Donut requires finite RGB pixels in [0, 1]");
        return static_cast<std::uint8_t>(std::lround(value * 255.0F));
    });
    // Pillow 13 uses the vertical pass first for a sufficiently large row shrink.
    const auto rows_lost = static_cast<std::int64_t>(height) - output_height;
    const auto cols_lost = static_cast<std::int64_t>(width) - output_width;
    if (rows_lost > 0 && rows_lost > cols_lost * 2) {
        bytes = resize_axis(bytes, height, width, output_height, true);
        height = output_height;
    }
    if (width != output_width)
        bytes = resize_axis(bytes, height, width, output_width, false);
    if (height != output_height)
        bytes = resize_axis(bytes, height, output_width, output_height, true);

    const auto plane = static_cast<std::size_t>(output_height) * output_width;
    std::vector<float> chw(3 * plane);
    for (std::size_t pixel = 0; pixel < plane; ++pixel) {
        for (std::size_t channel = 0; channel < 3; ++channel) {
            const auto normalized = static_cast<float>(bytes[3 * pixel + channel] / 255.0);
            chw[channel * plane + pixel] = (normalized - 0.5F) / 0.5F;
        }
    }
    return chw;
}

} // namespace trtmc::donut
