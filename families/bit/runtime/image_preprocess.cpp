/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/bit/runtime/image_preprocess.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <utility>

namespace trtmc::bit {
namespace {

constexpr int kCoefficientBits = 22;
constexpr int kCoefficientScale = 1 << kCoefficientBits;

struct FilterSpan {
    std::size_t first;
    std::vector<int> coefficients;
};

// Pillow 13.0.0 (see NOTICE) resizes each RGB channel with a separable triangle filter. Widen the
// support when shrinking and normalize the truncated support at an edge.
std::vector<FilterSpan> make_plan(std::int32_t input, std::int32_t output, std::int32_t crop) {
    const double scale = static_cast<double>(input) / output;
    const double radius = std::max(1.0, scale);
    const double inverse_radius = 1.0 / radius;
    const auto offset = (output - crop) / 2;
    std::vector<FilterSpan> result;
    result.reserve(static_cast<std::size_t>(crop));
    for (std::int32_t index = 0; index < crop; ++index) {
        const double center = (offset + index + 0.5) * scale;
        const auto first = static_cast<std::int32_t>(std::max(0.0, center - radius + 0.5));
        const auto end =
            static_cast<std::int32_t>(std::min(static_cast<double>(input), center + radius + 0.5));
        std::vector<double> weights;
        weights.reserve(static_cast<std::size_t>(end - first));
        double total = 0.0;
        for (auto sample = first; sample < end; ++sample) {
            const double distance = std::abs((sample - center + 0.5) * inverse_radius);
            const double weight = std::max(0.0, 1.0 - distance);
            weights.push_back(weight);
            total += weight;
        }
        FilterSpan span{static_cast<std::size_t>(first), {}};
        span.coefficients.reserve(weights.size());
        for (const double weight : weights)
            span.coefficients.push_back(static_cast<int>(weight / total * kCoefficientScale + 0.5));
        result.push_back(std::move(span));
    }
    return result;
}

std::uint8_t apply(const std::uint8_t* source, std::size_t stride, const FilterSpan& span) {
    std::int64_t sum = kCoefficientScale / 2;
    for (std::size_t i = 0; i < span.coefficients.size(); ++i) {
        sum += static_cast<std::int64_t>(source[(span.first + i) * stride]) * span.coefficients[i];
    }
    return static_cast<std::uint8_t>(std::min<std::int64_t>(255, sum >> kCoefficientBits));
}

} // namespace

std::vector<float> preprocess(Span<const std::uint8_t> image, std::int32_t height,
                              std::int32_t width, std::int32_t side) {
    if (!image.data() || height <= 0 || width <= 0 || side <= 0 || side > kImageSide ||
        static_cast<std::uint64_t>(height) * width * 3 != image.size()) {
        throw std::invalid_argument("BiT-50 requires nonempty packed RGB input and a valid crop");
    }
    const auto longest =
        static_cast<std::int64_t>(side) * std::max(height, width) / std::min(height, width);
    if (longest > std::numeric_limits<std::int32_t>::max())
        throw std::invalid_argument("BiT-50 resized image dimensions exceed int32");
    const auto resized_h = height <= width ? side : static_cast<std::int32_t>(longest);
    const auto resized_w = height >= width ? side : static_cast<std::int32_t>(longest);
    auto horizontal = make_plan(width, resized_w, side);
    auto vertical = make_plan(height, resized_h, side);
    // Pillow rounds to bytes between passes. Keep its pass order when it
    // shrinks height much more than width, and transpose the traversal.
    const auto height_shrink = static_cast<std::int64_t>(height) - resized_h;
    const auto width_shrink = static_cast<std::int64_t>(width) - resized_w;
    const bool vertical_first = height_shrink > 0 && height_shrink > 2 * width_shrink;
    const auto& first = vertical_first ? vertical : horizontal;
    auto& second = vertical_first ? horizontal : vertical;

    const auto first_outer = second.front().first;
    const auto end_outer = second.back().first + second.back().coefficients.size();
    for (auto& span : second)
        span.first -= first_outer;

    const auto source_row = static_cast<std::size_t>(width) * 3;
    const auto inner_stride = vertical_first ? source_row : 3;
    const auto outer_stride = vertical_first ? 3 : source_row;
    const auto intermediate_row = static_cast<std::size_t>(side) * 3;
    std::vector<std::uint8_t> intermediate((end_outer - first_outer) * intermediate_row);
    for (auto outer = first_outer; outer < end_outer; ++outer) {
        const auto* source = image.data() + outer * outer_stride;
        auto* target = intermediate.data() + (outer - first_outer) * intermediate_row;
        for (std::int32_t inner = 0; inner < side; ++inner) {
            for (std::size_t channel = 0; channel < 3; ++channel)
                target[static_cast<std::size_t>(inner) * 3 + channel] =
                    apply(source + channel, inner_stride, first[inner]);
        }
    }

    const auto plane = static_cast<std::size_t>(side) * side;
    std::vector<float> output(3 * plane);
    for (std::int32_t outer = 0; outer < side; ++outer) {
        for (std::int32_t inner = 0; inner < side; ++inner) {
            const auto y = static_cast<std::size_t>(vertical_first ? inner : outer);
            const auto x = static_cast<std::size_t>(vertical_first ? outer : inner);
            for (std::size_t channel = 0; channel < 3; ++channel) {
                const auto value =
                    apply(intermediate.data() + static_cast<std::size_t>(inner) * 3 + channel,
                          intermediate_row, second[outer]);
                const auto index = channel * plane + y * side + x;
                const float rescaled = static_cast<float>(value) / 255.0F;
                output[index] = (rescaled - 0.5F) * 2.0F;
            }
        }
    }
    return output;
}

} // namespace trtmc::bit
