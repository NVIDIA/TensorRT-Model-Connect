/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/git/runtime/image_preprocess.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace trtmc {

namespace {

// Pillow's resampler, reproduced coefficient for coefficient. The reference
// processor resamples with PIL, and a float resize or a differently
// normalised kernel lands a few least-significant bits away on every pixel.
//
// The processor selects bilinear or bicubic interpolation. Their kernels
// and support radii feed the same separable coefficient calculation.
constexpr std::int32_t kPillowPrecisionBits = 22;
constexpr std::int64_t kPillowScale = std::int64_t{1} << kPillowPrecisionBits;
constexpr std::int64_t kPillowRounding = std::int64_t{1} << (kPillowPrecisionBits - 1);

struct PillowSpan {
    std::int32_t first{0};
    std::vector<std::int32_t> weights;
};

double pillow_bilinear(double value) {
    value = std::abs(value);
    return value < 1.0 ? 1.0 - value : 0.0;
}

double pillow_bicubic(double value) {
    constexpr double kA = -0.5;
    value = std::abs(value);
    if (value < 1.0)
        return ((kA + 2.0) * value - (kA + 3.0)) * value * value + 1.0;
    if (value < 2.0)
        return ((kA * value - 5.0 * kA) * value + 8.0 * kA) * value - 4.0 * kA;
    return 0.0;
}

double filter_support(GitResample resample) {
    return resample == GitResample::kBicubic ? 2.0 : 1.0;
}

double apply_filter(GitResample resample, double value) {
    return resample == GitResample::kBicubic ? pillow_bicubic(value) : pillow_bilinear(value);
}

std::vector<PillowSpan> make_pillow_plan(std::int32_t input_size, std::int32_t output_size,
                                         std::int32_t crop_start, std::int32_t crop_size,
                                         GitResample resample) {
    const double scale = static_cast<double>(input_size) / output_size;
    const double filter_scale = std::max(scale, 1.0);
    const double support = filter_support(resample) * filter_scale;
    const double inverse_filter_scale = 1.0 / filter_scale;
    std::vector<PillowSpan> plan(static_cast<std::size_t>(crop_size));
    for (std::int32_t output_index = 0; output_index < crop_size; ++output_index) {
        const double center = (static_cast<double>(crop_start) + output_index + 0.5) * scale;
        const auto first = static_cast<std::int32_t>(std::max(0.0, center - support + 0.5));
        const auto end =
            static_cast<std::int32_t>(std::min<double>(input_size, center + support + 0.5));
        if (end <= first)
            throw std::runtime_error("git Pillow resize produced empty support");

        auto& span = plan[static_cast<std::size_t>(output_index)];
        span.first = first;
        std::vector<double> floating(static_cast<std::size_t>(end - first));
        double total = 0.0;
        for (std::int32_t index = first; index < end; ++index) {
            const double weight = apply_filter(
                resample, (static_cast<double>(index) - center + 0.5) * inverse_filter_scale);
            floating[static_cast<std::size_t>(index - first)] = weight;
            total += weight;
        }
        if (!std::isfinite(total) || total == 0.0)
            throw std::runtime_error("git Pillow resize has invalid coefficients");
        span.weights.reserve(floating.size());
        for (double weight : floating) {
            const double scaled = weight / total * static_cast<double>(kPillowScale);
            if (!std::isfinite(scaled) ||
                scaled < static_cast<double>(std::numeric_limits<std::int32_t>::min()) ||
                scaled > static_cast<double>(std::numeric_limits<std::int32_t>::max())) {
                throw std::runtime_error("git Pillow resize coefficient overflowed");
            }
            span.weights.push_back(
                static_cast<std::int32_t>(scaled < 0.0 ? scaled - 0.5 : scaled + 0.5));
        }
    }
    return plan;
}

std::uint8_t apply_pillow_span(const std::uint8_t* source, std::size_t stride,
                               const PillowSpan& span, std::int32_t input_start) {
    std::int64_t sum = kPillowRounding;
    const auto offset = static_cast<std::size_t>(span.first - input_start);
    for (std::size_t index = 0; index < span.weights.size(); ++index)
        sum += static_cast<std::int64_t>(source[(offset + index) * stride]) * span.weights[index];
    if (sum <= 0)
        return 0;
    return static_cast<std::uint8_t>(std::min<std::int64_t>(sum >> kPillowPrecisionBits, 255));
}

struct Axis {
    std::int32_t input;
    std::int32_t resized;
    std::int32_t crop;
    std::size_t source_stride;
};

std::vector<float> resize_crop(const float* source, Axis rows, Axis columns, GitResample resample) {
    const auto plan = [resample](Axis axis) {
        return make_pillow_plan(axis.input, axis.resized, (axis.resized - axis.crop) / 2, axis.crop,
                                resample);
    };
    const auto horizontal = plan(columns), vertical = plan(rows);
    const auto first_row = vertical.front().first, first_column = horizontal.front().first;
    const auto covered_rows = static_cast<std::size_t>(vertical.back().first - first_row) +
                              vertical.back().weights.size();
    const auto covered_columns = static_cast<std::size_t>(horizontal.back().first - first_column) +
                                 horizontal.back().weights.size();
    const auto stride = static_cast<std::size_t>(columns.crop) * 3;
    if (covered_rows > std::numeric_limits<std::size_t>::max() / stride ||
        covered_columns > std::numeric_limits<std::size_t>::max() / 3)
        throw std::invalid_argument("git resize scratch size overflow");
    std::vector<std::uint8_t> row(covered_columns * 3);
    std::vector<std::uint8_t> intermediate(covered_rows * stride);
    for (std::size_t y = 0; y < covered_rows; ++y) {
        for (std::size_t x = 0; x < covered_columns; ++x) {
            const auto offset =
                (y + first_row) * rows.source_stride + (x + first_column) * columns.source_stride;
            for (std::size_t c = 0; c < 3; ++c)
                row[x * 3 + c] = static_cast<std::uint8_t>(
                    std::lround(std::clamp(source[offset + c], 0.0F, 1.0F) * 255.0F));
        }
        for (std::size_t x = 0; x < horizontal.size(); ++x)
            for (std::size_t c = 0; c < 3; ++c)
                intermediate[y * stride + x * 3 + c] =
                    apply_pillow_span(row.data() + c, 3, horizontal[x], first_column);
    }

    std::vector<float> result(static_cast<std::size_t>(rows.crop) * stride);
    for (std::size_t y = 0; y < vertical.size(); ++y)
        for (std::size_t x = 0; x < stride; ++x)
            result[y * stride + x] = static_cast<float>(apply_pillow_span(
                                         intermediate.data() + x, stride, vertical[y], first_row)) /
                                     255.0F;
    return result;
}

void validate(const GitPreprocessConfig& config) {
    if (config.input_image_h <= 0 || config.input_image_w <= 0)
        throw std::invalid_argument("git input dimensions must be positive");
    if (config.image_mean.size() != 3 || config.image_std.size() != 3)
        throw std::invalid_argument("git image mean/std must contain three channels");
    for (float value : config.image_std) {
        if (value == 0.0F)
            throw std::invalid_argument("git image std must be non-zero");
    }
    if (config.resample != GitResample::kBilinear && config.resample != GitResample::kBicubic)
        throw std::invalid_argument("git supports bilinear and bicubic resize only");
}

} // namespace

GitResizeShape git_resize_shape(std::int32_t image_height, std::int32_t image_width,
                                const GitPreprocessConfig& config) {
    if (image_height < 1 || image_width < 1 || image_height > 8192 || image_width > 8192)
        throw std::invalid_argument("git expects an image with 1 to 8192 pixels per side");
    validate(config);

    const auto shortest = std::min(image_height, image_width);
    const auto longest = std::max(image_height, image_width);
    const auto scaled = static_cast<std::int64_t>(config.shortest_edge) * longest / shortest;
    if (scaled < 1 || scaled > std::numeric_limits<std::int32_t>::max() ||
        static_cast<std::size_t>(image_height) >
            std::numeric_limits<std::size_t>::max() / image_width / 3)
        throw std::invalid_argument("git resize geometry exceeds its coordinate range");
    const auto scaled_longest = static_cast<std::int32_t>(scaled);
    const auto resized_h = image_height <= image_width ? config.shortest_edge : scaled_longest;
    const auto resized_w = image_width <= image_height ? config.shortest_edge : scaled_longest;
    if (resized_h < config.input_image_h || resized_w < config.input_image_w)
        throw std::invalid_argument("git resized image cannot cover its center crop");

    return {resized_h, resized_w};
}

std::vector<float> preprocess_git_image(const float* image_pixels, std::int32_t image_height,
                                        std::int32_t image_width,
                                        const GitPreprocessConfig& config) {
    if (image_pixels == nullptr || image_height <= 0 || image_width <= 0)
        throw std::invalid_argument("git source image must be non-empty");
    const auto [resized_h, resized_w] = git_resize_shape(image_height, image_width, config);
    const Axis rows{image_height, resized_h, config.input_image_h,
                    static_cast<std::size_t>(image_width) * 3};
    const Axis columns{image_width, resized_w, config.input_image_w, 3};
    // Pillow rounds between its separable passes. Preserve its pass order
    // while computing only the spans needed by the final center crop.
    const auto shrink_y = static_cast<std::int64_t>(image_height) - resized_h;
    const auto shrink_x = static_cast<std::int64_t>(image_width) - resized_w;
    const bool transpose = shrink_y > 0 && shrink_y > 2 * shrink_x;
    const auto plane = static_cast<std::size_t>(rows.crop) * columns.crop;
    if (plane > std::vector<float>{}.max_size() / 3)
        throw std::invalid_argument("git crop size overflow");
    const auto crop = transpose ? resize_crop(image_pixels, columns, rows, config.resample)
                                : resize_crop(image_pixels, rows, columns, config.resample);
    std::vector<float> pixel_values(3 * plane);
    for (std::size_t y = 0; y < static_cast<std::size_t>(rows.crop); ++y) {
        for (std::size_t x = 0; x < static_cast<std::size_t>(columns.crop); ++x) {
            const auto source = transpose ? (x * rows.crop + y) * 3 : (y * columns.crop + x) * 3;
            for (std::size_t c = 0; c < 3; ++c)
                pixel_values[c * plane + y * columns.crop + x] =
                    (crop[source + c] - config.image_mean[c]) / config.image_std[c];
        }
    }
    return pixel_values;
}

} // namespace trtmc
