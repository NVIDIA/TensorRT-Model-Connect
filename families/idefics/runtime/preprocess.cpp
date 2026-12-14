/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/idefics/runtime/preprocess.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace trtmc::idefics {
namespace {
constexpr int kPrecision = 22;
struct Filter {
    int first;
    std::vector<std::int32_t> coefficients;
};

double bicubic(double distance) {
    const double x = std::abs(distance);
    if (x < 1)
        return ((1.5 * x - 2.5) * x) * x + 1;
    if (x < 2)
        return ((-0.5 * x + 2.5) * x - 4) * x + 2;
    return 0;
}

std::vector<Filter> filters(int src, int dst) {
    const double scale = static_cast<double>(src) / dst;
    const double spread = std::max(1.0, scale);
    std::vector<Filter> result;
    for (int i = 0; i < dst; ++i) {
        const double center = (i + 0.5) * scale;
        const int first = std::max(0, static_cast<int>(center - 2 * spread + 0.5));
        const int last = std::min(src, static_cast<int>(center + 2 * spread + 0.5));
        std::vector<double> weights;
        double total = 0;
        for (int j = first; j < last; ++j) {
            const double weight = bicubic((j + 0.5 - center) / spread);
            weights.push_back(weight);
            total += weight;
        }
        Filter filter{first, {}};
        for (double weight : weights)
            filter.coefficients.push_back(
                static_cast<std::int32_t>(std::lround(weight / total * (1 << kPrecision))));
        result.push_back(std::move(filter));
    }
    return result;
}

std::uint8_t sample(const std::uint8_t* pixels, std::size_t stride, const Filter& filter) {
    std::int64_t total = 1 << (kPrecision - 1);
    for (std::size_t i = 0; i < filter.coefficients.size(); ++i)
        total +=
            static_cast<std::int64_t>(pixels[(filter.first + i) * stride]) * filter.coefficients[i];
    return static_cast<std::uint8_t>(std::clamp<std::int64_t>(total >> kPrecision, 0, 255));
}
std::vector<std::uint8_t> resize_axis(const std::vector<std::uint8_t>& input, int height, int width,
                                      int size, bool horizontal) {
    if (size == (horizontal ? width : height))
        return input;
    constexpr int channels = 3;
    const auto coefficients = filters(horizontal ? width : height, size);
    const int output_height = horizontal ? height : size;
    const int output_width = horizontal ? size : width;
    const auto input_row = static_cast<std::size_t>(width) * channels;
    std::vector<std::uint8_t> result(static_cast<std::size_t>(output_height) * output_width *
                                     channels);
    for (int y = 0; y < output_height; ++y)
        for (int x = 0; x < output_width; ++x)
            for (int c = 0; c < channels; ++c) {
                const auto* base = input.data() + (horizontal ? y * input_row : x * channels) + c;
                const auto out = (static_cast<std::size_t>(y) * output_width + x) * channels + c;
                result[out] = sample(base, horizontal ? channels : input_row,
                                     coefficients[horizontal ? x : y]);
            }
    return result;
}
} // namespace

std::vector<float> preprocess(const float* pixels, std::size_t count, std::size_t height,
                              std::size_t width, int size) {
    constexpr std::size_t channels = 3;
    if (!pixels || size <= 0 || size > 2048 || width == 0 || height == 0 ||
        width > std::numeric_limits<int>::max() / 4 ||
        height > std::numeric_limits<int>::max() / 4 ||
        height > std::numeric_limits<std::size_t>::max() / width / channels ||
        count != height * width * channels)
        throw std::invalid_argument("Invalid IDEFICS RGB image dimensions");

    std::vector<std::uint8_t> source;
    source.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        const float value = pixels[i];
        if (!std::isfinite(value) || value < 0 || value > 1)
            throw std::invalid_argument("IDEFICS expects finite RGB pixels in [0, 1]");
        source.push_back(static_cast<std::uint8_t>(std::lround(value * 255.0F)));
    }
    const auto h = static_cast<int>(height);
    const auto w = static_cast<int>(width);
    // Match Pillow 13's pass order because each pass rounds to 8-bit pixels.
    const bool vertical_first = h > size && h - size > 2 * (w - size);
    auto resized = vertical_first
                       ? resize_axis(resize_axis(source, h, w, size, false), size, w, size, true)
                       : resize_axis(resize_axis(source, h, w, size, true), h, size, size, false);
    constexpr std::array<float, channels> mean{0.48145466F, 0.4578275F, 0.40821073F};
    constexpr std::array<float, channels> stddev{0.26862954F, 0.26130258F, 0.27577711F};
    const std::size_t plane = static_cast<std::size_t>(size) * size;
    std::vector<float> result(channels * plane);
    for (std::size_t c = 0; c < channels; ++c)
        for (int y = 0; y < size; ++y)
            for (int x = 0; x < size; ++x) {
                const auto value = resized[(static_cast<std::size_t>(y) * size + x) * channels + c];
                result[c * plane + y * size + x] =
                    (static_cast<float>(value) / 255.0F - mean[c]) / stddev[c];
            }
    return result;
}
} // namespace trtmc::idefics
