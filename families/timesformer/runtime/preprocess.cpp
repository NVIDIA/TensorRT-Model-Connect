/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/timesformer/runtime/preprocess.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <utility>

namespace trtmc::timesformer {
namespace {

constexpr int kMaxInputSize = 8192;
constexpr int kMaxResizeSize = 16384;
constexpr int kFractionBits = 22;

struct Span {
    int first;
    std::vector<std::int32_t> coefficients;
};

std::vector<Span> crop_spans(int input, int resized) {
    const auto scale = static_cast<double>(input) / resized;
    const auto support = std::max(scale, 1.0);
    const auto inverse_support = 1.0 / support;
    const auto crop = (resized - kImageSize) / 2;
    std::vector<Span> result;
    result.reserve(kImageSize);
    for (int i = 0; i < kImageSize; ++i) {
        const auto center = (crop + i + 0.5) * scale;
        const int first = std::max(0, static_cast<int>(center - support + 0.5));
        const int end = std::min(input, static_cast<int>(center + support + 0.5));
        std::vector<double> weights;
        double total = 0.0;
        for (int source = first; source < end; ++source) {
            const auto weight =
                std::max(0.0, 1.0 - std::abs((source - center + 0.5) * inverse_support));
            weights.push_back(weight);
            total += weight;
        }
        Span span{first, {}};
        span.coefficients.reserve(weights.size());
        for (double weight : weights)
            span.coefficients.push_back(
                static_cast<std::int32_t>(weight / total * (1 << kFractionBits) + 0.5));
        result.push_back(std::move(span));
    }
    return result;
}

std::uint8_t resample(const std::uint8_t* source, int stride, const Span& span) {
    std::int64_t sum = 1 << (kFractionBits - 1);
    for (std::size_t i = 0; i < span.coefficients.size(); ++i)
        sum += static_cast<std::int64_t>(source[(span.first + i) * stride]) * span.coefficients[i];
    return static_cast<std::uint8_t>(std::min<std::int64_t>(sum >> kFractionBits, 255));
}

} // namespace

std::vector<float> preprocess(const VideoFrameView& frame) {
    const int height = frame.height, width = frame.width;
    if (!frame.pixels || height < 1 || width < 1 || height > kMaxInputSize ||
        width > kMaxInputSize ||
        frame.element_count != static_cast<std::size_t>(height) * width * 3)
        throw std::invalid_argument("timesformer invalid RGB frame storage or dimensions");

    const int shortest = std::min(height, width);
    const int resized_h = kImageSize * height / shortest;
    const int resized_w = kImageSize * width / shortest;
    if (resized_h > kMaxResizeSize || resized_w > kMaxResizeSize)
        throw std::invalid_argument(
            "timesformer frame aspect ratio exceeds supported resize extent");

    const auto* pixels = static_cast<const std::uint8_t*>(frame.pixels);
    std::vector<std::uint8_t> converted;
    switch (frame.format) {
    case VideoFrameFormat::kRgb8:
        break;
    case VideoFrameFormat::kRgbFloat32: {
        const auto* floats = static_cast<const float*>(frame.pixels);
        converted.resize(frame.element_count);
        for (std::size_t i = 0; i < frame.element_count; ++i) {
            const float value = floats[i];
            if (!std::isfinite(value) || value < 0.F || value > 1.F)
                throw std::invalid_argument(
                    "timesformer float RGB values must be finite and in [0,1]");
            converted[i] = static_cast<std::uint8_t>(std::lround(value * 255.F));
        }
        pixels = converted.data();
        break;
    }
    default:
        throw std::invalid_argument("timesformer unsupported frame format");
    }

    // Match Pillow 13.0.0 bilinear coefficients and pass order. See NOTICE.
    // Each pass rounds to RGB8. Compute only the columns and rows retained by the crop.
    const auto columns = crop_spans(width, resized_w);
    const auto rows = crop_spans(height, resized_h);
    const int height_reduction = height - resized_h;
    const bool vertical_first = height_reduction > 0 && height_reduction > 2 * (width - resized_w);
    const auto& first_pass = vertical_first ? rows : columns;
    const auto& second_pass = vertical_first ? columns : rows;
    const int lines = vertical_first ? width : height;
    const int line_stride = vertical_first ? 3 : width * 3;
    const int pixel_stride = vertical_first ? width * 3 : 3;

    constexpr int kLineSize = kImageSize * 3;
    std::vector<std::uint8_t> intermediate(static_cast<std::size_t>(lines) * kLineSize);
    for (int line = 0; line < lines; ++line)
        for (int pixel = 0; pixel < kImageSize; ++pixel)
            for (int c = 0; c < 3; ++c)
                intermediate[line * kLineSize + pixel * 3 + c] =
                    resample(pixels + line * line_stride + c, pixel_stride, first_pass[pixel]);

    std::vector<float> result(3 * kImageSize * kImageSize);
    for (int c = 0; c < 3; ++c)
        for (int y = 0; y < kImageSize; ++y)
            for (int x = 0; x < kImageSize; ++x) {
                const int pixel = vertical_first ? y : x;
                const int line = vertical_first ? x : y;
                const auto byte =
                    resample(intermediate.data() + pixel * 3 + c, kLineSize, second_pass[line]);
                const auto scaled = static_cast<float>(static_cast<double>(byte) / 255.0);
                result[(c * kImageSize + y) * kImageSize + x] = (scaled - 0.45F) / 0.225F;
            }
    return result;
}

} // namespace trtmc::timesformer
