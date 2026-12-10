/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/pp_lcnet/runtime/preprocess.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace trtmc::pp_lcnet {
namespace {

constexpr std::uint64_t kMaxPixels = 16U * 1024U * 1024U;
constexpr int kShortEdge = 256;
constexpr int kChannels = 3;
constexpr std::size_t kPlane = kCropSize * kCropSize;

struct Span {
    int first;
    std::vector<double> weights;
};

// The processor rounds positive resize and crop coordinates to nearest even.
std::uint64_t rounded_ratio(std::uint64_t numerator, std::uint64_t denominator) {
    const auto quotient = numerator / denominator;
    const auto remainder = numerator % denominator;
    return quotient +
           (remainder * 2 > denominator || (remainder * 2 == denominator && quotient % 2 != 0));
}

auto crop_filter(int input, int resized) {
    std::array<Span, kCropSize> spans;
    const double scale = static_cast<double>(input) / resized;
    const double radius = std::max(1.0, scale);
    const auto crop_start = static_cast<int>(rounded_ratio(resized - kCropSize, 2));
    for (std::size_t x = 0; x < spans.size(); ++x) {
        const double center = (crop_start + static_cast<double>(x) + 0.5) * scale;
        const auto start = std::max(0, static_cast<int>(center - radius + 0.5));
        const auto end = std::min(input, static_cast<int>(center + radius + 0.5));
        auto& span = spans[x];
        span.first = start;
        double total = 0;
        for (int tap = start; tap < end; ++tap) {
            const double weight = std::max(0.0, 1.0 - std::abs((tap + 0.5 - center) / radius));
            span.weights.push_back(weight);
            total += weight;
        }
        for (double& weight : span.weights)
            weight /= total;
    }
    return spans;
}

std::uint8_t filter(const std::uint8_t* source, std::size_t stride, const Span& span) {
    double sum = 0;
    for (std::size_t tap = 0; tap < span.weights.size(); ++tap)
        sum += source[(static_cast<std::size_t>(span.first) + tap) * stride] * span.weights[tap];
    return static_cast<std::uint8_t>(std::clamp(std::lround(sum), 0L, 255L));
}

} // namespace

std::vector<float> preprocess(const float* rgb, std::uint32_t height, std::uint32_t width) {
    const auto size = static_cast<std::uint64_t>(height) * width;
    if (rgb == nullptr || size == 0 || size > kMaxPixels ||
        static_cast<std::uint64_t>(height) * kCropSize > kMaxPixels)
        throw std::invalid_argument("PP-LCNet image is empty or exceeds the preprocessing limit");

    const auto short_edge = std::min(height, width);
    const auto resized_h =
        rounded_ratio(static_cast<std::uint64_t>(height) * kShortEdge, short_edge);
    const auto resized_w =
        rounded_ratio(static_cast<std::uint64_t>(width) * kShortEdge, short_edge);
    if (resized_h > kMaxPixels || resized_w > kMaxPixels)
        throw std::invalid_argument(
            "PP-LCNet resized image dimensions exceed the preprocessing limit");

    std::vector<std::uint8_t> image(size * kChannels);
    std::transform(rgb, rgb + image.size(), image.begin(), [](float pixel) {
        if (!std::isfinite(pixel) || pixel < 0.0F || pixel > 1.0F)
            throw std::invalid_argument("PP-LCNet expects finite RGB pixels in [0, 1]");
        return static_cast<std::uint8_t>(std::lround(pixel * 255.0F));
    });

    // Retain only the columns used by the center crop. The reference rounds to
    // uint8 between the two antialiased bilinear passes.
    const auto horizontal = crop_filter(static_cast<int>(width), static_cast<int>(resized_w));
    const auto vertical = crop_filter(static_cast<int>(height), static_cast<int>(resized_h));
    const std::size_t row_size = kCropSize * kChannels;
    std::vector<std::uint8_t> intermediate(static_cast<std::size_t>(height) * row_size);
    for (std::size_t y = 0; y < height; ++y) {
        const auto* row = image.data() + y * width * kChannels;
        for (std::size_t x = 0; x < horizontal.size(); ++x) {
            for (std::size_t c = 0; c < kChannels; ++c)
                intermediate[y * row_size + x * kChannels + c] =
                    filter(row + c, kChannels, horizontal[x]);
        }
    }

    constexpr std::array kMean{0.406F, 0.456F, 0.485F};
    constexpr std::array kStd{0.225F, 0.224F, 0.229F};
    std::vector<float> result(kPlane * kChannels);
    for (std::size_t y = 0; y < vertical.size(); ++y) {
        for (std::size_t x = 0; x < horizontal.size(); ++x) {
            for (std::size_t c = 0; c < kChannels; ++c) {
                const float scaled =
                    filter(intermediate.data() + x * kChannels + c, row_size, vertical[y]) / 255.0F;
                result[(kChannels - 1 - c) * kPlane + y * kCropSize + x] =
                    (scaled - kMean[c]) / kStd[c];
            }
        }
    }
    return result;
}

} // namespace trtmc::pp_lcnet
