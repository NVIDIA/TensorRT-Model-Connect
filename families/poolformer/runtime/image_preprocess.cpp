/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/poolformer/runtime/image_preprocess.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace trtmc::poolformer {
namespace {

constexpr std::int32_t kPrecisionBits = 22;
constexpr std::int64_t kCoefficientScale = std::int64_t{1} << kPrecisionBits;
constexpr std::size_t kChannels = 3;
constexpr double kByteToUnit = 1.0 / 255.0;

struct Span {
    std::size_t first{0};
    std::vector<std::int32_t> coefficients;
};

double bicubic(double distance) {
    constexpr double a = -0.5;
    const auto x = std::abs(distance);
    if (x < 1.0)
        return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
    if (x < 2.0)
        return (((x - 5.0) * x + 8.0) * x - 4.0) * a;
    return 0.0;
}

// Build Pillow bicubic coefficients only for pixels retained by the center crop.
// See families/poolformer/NOTICE for the resampler attribution.
std::vector<Span> crop_plan(std::int32_t input_size, std::int32_t resize_size,
                            std::int32_t crop_size) {
    const double scale = static_cast<double>(input_size) / static_cast<double>(resize_size);
    const double filter_scale = std::max(scale, 1.0);
    const double inverse_filter_scale = 1.0 / filter_scale;
    const double support = 2.0 * filter_scale;
    const auto offset = (resize_size - crop_size) / 2;
    std::vector<Span> plan(static_cast<std::size_t>(crop_size));
    for (std::int32_t index = 0; index < crop_size; ++index) {
        const double center = (static_cast<double>(index + offset) + 0.5) * scale;
        const auto lo = static_cast<std::size_t>(std::max(0.0, center - support + 0.5));
        const auto hi = static_cast<std::size_t>(
            std::min(static_cast<double>(input_size), center + support + 0.5));
        auto& span = plan[static_cast<std::size_t>(index)];
        span.first = lo;
        std::vector<double> weights(hi - lo);
        double total = 0.0;
        for (std::size_t j = lo; j < hi; ++j) {
            const double weight =
                bicubic((static_cast<double>(j) - center + 0.5) * inverse_filter_scale);
            weights[j - lo] = weight;
            total += weight;
        }
        span.coefficients.reserve(weights.size());
        for (double weight : weights) {
            const auto scaled = weight / total * kCoefficientScale;
            span.coefficients.push_back(
                static_cast<std::int32_t>(scaled + (scaled < 0.0 ? -0.5 : 0.5)));
        }
    }
    return plan;
}

std::uint8_t rounded_byte(std::int64_t sum) {
    return static_cast<std::uint8_t>(
        std::clamp(sum / kCoefficientScale, std::int64_t{0}, std::int64_t{255}));
}

std::uint8_t convolve_rgb_channel(const std::uint8_t* row, const Span& span) {
    std::int64_t sum = kCoefficientScale / 2;
    for (std::size_t index = 0; index < span.coefficients.size(); ++index) {
        sum += static_cast<std::int64_t>(row[(span.first + index) * kChannels]) *
               span.coefficients[index];
    }
    return rounded_byte(sum);
}

std::uint8_t to_byte(float value) {
    return static_cast<std::uint8_t>(std::lround(std::clamp(value, 0.0F, 1.0F) * 255.0F));
}

void resize_horizontal_u8(const std::uint8_t* input_row, const std::vector<Span>& horizontal,
                          std::vector<std::uint8_t>& resized_row) {
    for (std::size_t x = 0; x < horizontal.size(); ++x) {
        for (std::size_t channel = 0; channel < kChannels; ++channel) {
            resized_row[x * kChannels + channel] =
                convolve_rgb_channel(input_row + channel, horizontal[x]);
        }
    }
}

std::size_t span_end(const Span& span) {
    return span.first + span.coefficients.size();
}

template <typename RowLoader>
std::vector<float> run_preprocess(std::int32_t image_height, std::int32_t image_width,
                                  const PreprocessConfig& config, RowLoader&& load_row) {
    const auto [resize_h, resize_w] =
        resized_dimensions(image_height, image_width, config.resize_shortest_edge);
    const auto horizontal = crop_plan(image_width, resize_w, config.image_size);
    const auto vertical = crop_plan(image_height, resize_h, config.image_size);
    const auto size = vertical.size();
    const auto plane = size * size;
    std::vector<std::uint8_t> input_row(static_cast<std::size_t>(image_width) * kChannels);
    std::vector<std::uint8_t> resized_row(horizontal.size() * kChannels);
    // Pillow 13 rounds after each pass, so the order affects RGB bytes.
    const auto height_reduction = static_cast<std::int64_t>(image_height) - resize_h;
    const auto width_reduction = static_cast<std::int64_t>(image_width) - resize_w;
    const bool vertical_first = height_reduction > 0 && height_reduction > 2 * width_reduction;
    const auto stride = vertical_first ? input_row.size() : resized_row.size();
    std::vector<std::int64_t> sums(size * stride, kCoefficientScale / 2);
    std::size_t first = 0;
    std::size_t end = 0;
    for (auto y = vertical.front().first; y < span_end(vertical.back()); ++y) {
        while (first < end && span_end(vertical[first]) <= y)
            ++first;
        while (end < vertical.size() && vertical[end].first <= y)
            ++end;
        if (first == end)
            continue;

        load_row(y, input_row);
        if (!vertical_first)
            resize_horizontal_u8(input_row.data(), horizontal, resized_row);
        const auto& row = vertical_first ? input_row : resized_row;
        for (auto output_y = first; output_y < end; ++output_y) {
            const auto& span = vertical[output_y];
            const auto coefficient = span.coefficients[y - span.first];
            auto* output = sums.data() + output_y * stride;
            for (std::size_t i = 0; i < stride; ++i)
                output[i] += static_cast<std::int64_t>(row[i]) * coefficient;
        }
    }

    std::vector<float> output(kChannels * plane);
    for (std::size_t y = 0; y < size; ++y) {
        auto& row = vertical_first ? input_row : resized_row;
        const auto* start = sums.data() + y * stride;
        std::transform(start, start + stride, row.begin(), rounded_byte);
        if (vertical_first)
            resize_horizontal_u8(row.data(), horizontal, resized_row);
        for (std::size_t x = 0; x < size; ++x) {
            for (std::size_t channel = 0; channel < kChannels; ++channel) {
                const auto byte = resized_row[x * kChannels + channel];
                const auto pixel = static_cast<float>(static_cast<double>(byte) * kByteToUnit);
                output[channel * plane + y * size + x] =
                    (pixel - config.image_mean[channel]) / config.image_std[channel];
            }
        }
    }
    return output;
}

} // namespace

void validate_preprocess_config(const PreprocessConfig& config) {
    if (config.image_size <= 0 || config.resize_shortest_edge < config.image_size)
        throw std::invalid_argument("poolformer resize shortest edge must cover the square crop");
    for (std::size_t channel = 0; channel < kChannels; ++channel) {
        if (!std::isfinite(config.image_mean[channel]) ||
            !std::isfinite(config.image_std[channel]) || config.image_std[channel] <= 0.0F) {
            throw std::invalid_argument(
                "poolformer RGB statistics must be finite with positive std");
        }
        const auto mean = static_cast<double>(config.image_mean[channel]);
        const double max_residual = std::max(std::abs(mean), std::abs(1.0 - mean));
        if (max_residual / config.image_std[channel] > std::numeric_limits<float>::max())
            throw std::invalid_argument("poolformer RGB normalization exceeds float32 range");
    }
}

std::pair<std::int32_t, std::int32_t> resized_dimensions(std::int32_t image_height,
                                                         std::int32_t image_width,
                                                         std::int32_t resize_shortest_edge) {
    if (image_height <= 0 || image_width <= 0 || resize_shortest_edge <= 0)
        throw std::invalid_argument("poolformer resize dimensions must be positive");
    const std::int32_t short_edge = std::min(image_height, image_width);
    const std::int32_t long_edge = std::max(image_height, image_width);
    const double scaled_long = static_cast<double>(resize_shortest_edge) *
                               static_cast<double>(long_edge) / static_cast<double>(short_edge);
    if (!std::isfinite(scaled_long) ||
        scaled_long > static_cast<double>(std::numeric_limits<std::int32_t>::max())) {
        throw std::invalid_argument("poolformer resized image aspect ratio overflows int32");
    }
    const auto new_long = std::max(resize_shortest_edge, static_cast<std::int32_t>(scaled_long));
    if (image_width <= image_height)
        return {new_long, resize_shortest_edge};
    return {resize_shortest_edge, new_long};
}

std::vector<float> preprocess_image_f32(const float* image_pixels, std::int32_t image_height,
                                        std::int32_t image_width, const PreprocessConfig& config) {
    if (image_pixels == nullptr || image_height <= 0 || image_width <= 0)
        throw std::invalid_argument("poolformer source image must be non-empty");
    validate_preprocess_config(config);

    const auto row_values = static_cast<std::size_t>(image_width) * kChannels;
    const auto height = static_cast<std::size_t>(image_height);
    if (height > std::numeric_limits<std::size_t>::max() / sizeof(float) / row_values)
        throw std::invalid_argument("poolformer source image is too large");
    const auto pixel_count = height * row_values;
    if (!std::all_of(image_pixels, image_pixels + pixel_count,
                     [](float pixel) { return std::isfinite(pixel); })) {
        throw std::invalid_argument("poolformer input pixels must be finite");
    }
    return run_preprocess(
        image_height, image_width, config,
        [image_pixels, row_values](std::size_t y, std::vector<std::uint8_t>& row) {
            const float* src = image_pixels + y * row_values;
            std::transform(src, src + row_values, row.begin(), to_byte);
        });
}

std::vector<float> preprocess_image_u8(const std::uint8_t* image_pixels, std::int32_t image_height,
                                       std::int32_t image_width, const PreprocessConfig& config) {
    if (image_pixels == nullptr || image_height <= 0 || image_width <= 0)
        throw std::invalid_argument("poolformer source image must be non-empty");
    validate_preprocess_config(config);

    const auto row_values = static_cast<std::size_t>(image_width) * kChannels;
    const auto height = static_cast<std::size_t>(image_height);
    if (height > std::numeric_limits<std::size_t>::max() / row_values)
        throw std::invalid_argument("poolformer source image is too large");
    return run_preprocess(
        image_height, image_width, config,
        [image_pixels, row_values](std::size_t y, std::vector<std::uint8_t>& row) {
            const std::uint8_t* src = image_pixels + y * row_values;
            std::copy(src, src + row_values, row.begin());
        });
}

} // namespace trtmc::poolformer
