/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/deit/runtime/image_preprocess.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace trtmc {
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

// Build the Pillow 12 bicubic coefficients only for pixels retained by the center crop.
// See the family NOTICE for the resampler attribution.
std::vector<Span> crop_plan(std::int32_t input_size, const DeitPreprocessConfig& config) {
    const double scale = static_cast<double>(input_size) / config.resize_size;
    const double filter_scale = std::max(scale, 1.0);
    const double inverse_filter_scale = 1.0 / filter_scale;
    const double support = 2.0 * filter_scale;
    const auto offset = (config.resize_size - config.image_size) / 2;
    std::vector<Span> plan(static_cast<std::size_t>(config.image_size));
    for (std::int32_t index = 0; index < config.image_size; ++index) {
        const double center = (index + offset + 0.5) * scale;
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

void resize_horizontal_row(const float* source, const std::vector<Span>& horizontal,
                           std::vector<std::uint8_t>& input_row,
                           std::vector<std::uint8_t>& resized_row) {
    std::transform(source, source + input_row.size(), input_row.begin(), to_byte);
    for (std::size_t x = 0; x < horizontal.size(); ++x) {
        for (std::size_t channel = 0; channel < kChannels; ++channel) {
            resized_row[x * kChannels + channel] =
                convolve_rgb_channel(input_row.data() + channel, horizontal[x]);
        }
    }
}

std::size_t span_end(const Span& span) {
    return span.first + span.coefficients.size();
}

void accumulate_vertical(const float* source, std::size_t row_values,
                         const std::vector<Span>& horizontal, const std::vector<Span>& vertical,
                         std::vector<std::int64_t>& sums) {
    std::vector<std::uint8_t> input_row(row_values);
    std::vector<std::uint8_t> resized_row(horizontal.size() * kChannels);
    std::size_t first = 0;
    std::size_t end = 0;

    // Filter spans have monotone starts and ends. Sweep the participating source
    // rows once and reuse each quantized horizontal result across active spans.
    for (auto y = vertical.front().first; y < span_end(vertical.back()); ++y) {
        while (first < end && span_end(vertical[first]) <= y)
            ++first;
        while (end < vertical.size() && vertical[end].first <= y)
            ++end;
        if (first == end)
            continue;

        resize_horizontal_row(source + y * row_values, horizontal, input_row, resized_row);
        for (auto output_y = first; output_y < end; ++output_y) {
            const auto& span = vertical[output_y];
            const auto coefficient = span.coefficients[y - span.first];
            auto* output = sums.data() + output_y * resized_row.size();
            for (std::size_t i = 0; i < resized_row.size(); ++i)
                output[i] += static_cast<std::int64_t>(resized_row[i]) * coefficient;
        }
    }
}

} // namespace

void validate_deit_preprocess_config(const DeitPreprocessConfig& config) {
    if (config.image_size <= 0 || config.resize_size < config.image_size)
        throw std::invalid_argument("deit resize must cover a positive square crop");
    for (std::size_t channel = 0; channel < kChannels; ++channel) {
        if (!std::isfinite(config.image_mean[channel]) ||
            !std::isfinite(config.image_std[channel]) || config.image_std[channel] <= 0.0F) {
            throw std::invalid_argument("deit RGB statistics must be finite with positive std");
        }
        const auto mean = static_cast<double>(config.image_mean[channel]);
        const double max_residual = std::max(std::abs(mean), std::abs(1.0 - mean));
        if (max_residual / config.image_std[channel] > std::numeric_limits<float>::max())
            throw std::invalid_argument("deit RGB normalization exceeds float32 range");
    }
}

std::vector<float> preprocess_deit_image(const float* image_pixels, std::int32_t image_height,
                                         std::int32_t image_width,
                                         const DeitPreprocessConfig& config) {
    if (image_pixels == nullptr || image_height <= 0 || image_width <= 0)
        throw std::invalid_argument("deit source image must be non-empty");
    validate_deit_preprocess_config(config);

    const auto row_values = static_cast<std::size_t>(image_width) * kChannels;
    const auto height = static_cast<std::size_t>(image_height);
    if (height > std::numeric_limits<std::size_t>::max() / sizeof(float) / row_values)
        throw std::invalid_argument("deit source image is too large");
    const auto pixel_count = height * row_values;
    // Reject nonfinite pixels even outside the retained filter spans.
    if (!std::all_of(image_pixels, image_pixels + pixel_count,
                     [](float pixel) { return std::isfinite(pixel); })) {
        throw std::invalid_argument("deit input pixels must be finite");
    }

    const auto horizontal = crop_plan(image_width, config);
    const auto vertical = crop_plan(image_height, config);
    const auto size = vertical.size();
    const auto plane = size * size;
    std::vector<float> output(kChannels * plane);
    // The accumulator size follows the model crop, independent of source height.
    std::vector<std::int64_t> sums(kChannels * plane, kCoefficientScale / 2);
    accumulate_vertical(image_pixels, row_values, horizontal, vertical, sums);
    for (std::size_t y = 0; y < size; ++y) {
        for (std::size_t x = 0; x < size; ++x) {
            for (std::size_t channel = 0; channel < kChannels; ++channel) {
                const auto byte = rounded_byte(sums[(y * size + x) * kChannels + channel]);
                const auto pixel = static_cast<float>(static_cast<double>(byte) * kByteToUnit);
                output[channel * plane + y * size + x] =
                    (pixel - config.image_mean[channel]) / config.image_std[channel];
            }
        }
    }
    return output;
}

} // namespace trtmc
