/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/metaclip_2/runtime/image_preprocess_seam.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace trtmc::metaclip_2 {

namespace {

// Pillow's bicubic resize, reproduced coefficient for coefficient: the
// reference processor resamples with PIL (resample=3), and a float bilinear or
// a Catmull-Rom cubic lands a few least-significant bits away on every pixel,
// which is enough to move the last digits of a cosine.
constexpr std::int32_t kPillowPrecisionBits = 22;
constexpr std::int64_t kPillowScale = std::int64_t{1} << kPillowPrecisionBits;
constexpr std::int64_t kPillowRounding = std::int64_t{1} << (kPillowPrecisionBits - 1);

struct PillowSpan {
    std::int32_t first{0};
    std::vector<std::int32_t> weights;
};

double pillow_cubic(double value) {
    constexpr double kA = -0.5;
    value = std::abs(value);
    if (value < 1.0)
        return ((kA + 2.0) * value - (kA + 3.0)) * value * value + 1.0;
    if (value < 2.0)
        return ((kA * value - 5.0 * kA) * value + 8.0 * kA) * value - 4.0 * kA;
    return 0.0;
}

std::vector<PillowSpan> make_pillow_plan(std::int32_t input_size, std::int32_t output_size) {
    const double scale = static_cast<double>(input_size) / output_size;
    const double filter_scale = std::max(scale, 1.0);
    const double support = 2.0 * filter_scale;
    const double inverse_filter_scale = 1.0 / filter_scale;
    std::vector<PillowSpan> plan(static_cast<std::size_t>(output_size));
    for (std::int32_t output_index = 0; output_index < output_size; ++output_index) {
        const double center = (static_cast<double>(output_index) + 0.5) * scale;
        const auto first = static_cast<std::int32_t>(std::max(0.0, center - support + 0.5));
        const auto end = std::min<std::int32_t>(
            input_size,
            static_cast<std::int32_t>(std::min<double>(input_size, center + support + 0.5)));
        if (end <= first)
            throw std::runtime_error("MetaCLIP 2 Pillow resize produced empty support");

        auto& span = plan[static_cast<std::size_t>(output_index)];
        span.first = first;
        std::vector<double> floating(static_cast<std::size_t>(end - first));
        double total = 0.0;
        for (std::int32_t index = first; index < end; ++index) {
            const double weight =
                pillow_cubic((static_cast<double>(index) - center + 0.5) * inverse_filter_scale);
            floating[static_cast<std::size_t>(index - first)] = weight;
            total += weight;
        }
        if (!std::isfinite(total) || total == 0.0)
            throw std::runtime_error("MetaCLIP 2 Pillow resize has invalid coefficients");
        span.weights.reserve(floating.size());
        for (double weight : floating) {
            const double scaled = weight / total * static_cast<double>(kPillowScale);
            if (!std::isfinite(scaled) ||
                scaled < static_cast<double>(std::numeric_limits<std::int32_t>::min()) ||
                scaled > static_cast<double>(std::numeric_limits<std::int32_t>::max())) {
                throw std::runtime_error("MetaCLIP 2 Pillow resize coefficient overflowed");
            }
            span.weights.push_back(
                static_cast<std::int32_t>(scaled < 0.0 ? scaled - 0.5 : scaled + 0.5));
        }
    }
    return plan;
}

std::uint8_t pillow_byte(std::int64_t sum) {
    if (sum <= 0)
        return 0;
    return static_cast<std::uint8_t>(std::min<std::int64_t>(sum >> kPillowPrecisionBits, 255));
}

std::vector<float> resize_pillow_bicubic(const float* source, std::int32_t input_h,
                                         std::int32_t input_w, std::int32_t output_h,
                                         std::int32_t output_w) {
    const auto input_stride = static_cast<std::size_t>(input_w) * 3;
    const auto output_stride = static_cast<std::size_t>(output_w) * 3;
    const auto horizontal_plan = make_pillow_plan(input_w, output_w);
    const auto vertical_plan = make_pillow_plan(input_h, output_h);
    std::vector<std::uint8_t> input_row(input_stride);
    std::vector<std::uint8_t> horizontal_row(output_stride);
    std::vector<std::int64_t> vertical_sum(static_cast<std::size_t>(output_h) * output_stride,
                                           kPillowRounding);
    std::size_t first = 0;
    std::size_t last = 0;

    // Vertical supports are ordered by source row. Accumulate all affected output rows
    // together so each input row is converted and filtered horizontally once.
    for (std::size_t row = 0; row < static_cast<std::size_t>(input_h); ++row) {
        const auto* pixels = source + row * input_stride;
        std::transform(pixels, pixels + input_stride, input_row.begin(), [](float value) {
            if (!std::isfinite(value) || value < 0.0F || value > 1.0F)
                throw std::invalid_argument("MetaCLIP 2 requires finite pixels in [0, 1]");
            return static_cast<std::uint8_t>(std::lround(value * 255.0F));
        });
        for (std::int32_t x = 0; x < output_w; ++x) {
            const auto& horizontal = horizontal_plan[static_cast<std::size_t>(x)];
            for (std::size_t channel = 0; channel < 3; ++channel) {
                std::int64_t sum = kPillowRounding;
                for (std::size_t tap = 0; tap < horizontal.weights.size(); ++tap) {
                    const auto index =
                        (static_cast<std::size_t>(horizontal.first) + tap) * 3 + channel;
                    sum += static_cast<std::int64_t>(input_row[index]) * horizontal.weights[tap];
                }
                horizontal_row[static_cast<std::size_t>(x) * 3 + channel] = pillow_byte(sum);
            }
        }

        while (first < vertical_plan.size() &&
               static_cast<std::size_t>(vertical_plan[first].first) +
                       vertical_plan[first].weights.size() <=
                   row)
            ++first;
        while (last < vertical_plan.size() &&
               static_cast<std::size_t>(vertical_plan[last].first) <= row)
            ++last;
        for (auto y = first; y < last; ++y) {
            const auto& vertical = vertical_plan[y];
            const auto weight = vertical.weights[row - static_cast<std::size_t>(vertical.first)];
            auto* sum = vertical_sum.data() + y * output_stride;
            for (std::size_t i = 0; i < output_stride; ++i)
                sum[i] += static_cast<std::int64_t>(horizontal_row[i]) * weight;
        }
    }
    std::vector<float> output(vertical_sum.size());
    std::transform(vertical_sum.begin(), vertical_sum.end(), output.begin(),
                   [](std::int64_t sum) { return static_cast<float>(pillow_byte(sum)) / 255.0F; });
    return output;
}

void validate(const ImagePreprocessConfig& config) {
    if (config.input_image_h <= 0 || config.input_image_w <= 0)
        throw std::invalid_argument("MetaCLIP 2 input dimensions must be positive");
    if (config.image_mean.size() != 3 || config.image_std.size() != 3)
        throw std::invalid_argument("MetaCLIP 2 image mean/std must contain three channels");
    for (std::size_t channel = 0; channel < 3; ++channel) {
        const auto mean = config.image_mean[channel];
        const auto stddev = config.image_std[channel];
        if (!std::isfinite(stddev) || stddev <= 0 || !std::isfinite(-mean / stddev) ||
            !std::isfinite((1.0F - mean) / stddev))
            throw std::invalid_argument("MetaCLIP 2 normalization must produce finite pixels");
    }
}

} // namespace

std::vector<float> preprocess_image(const float* image_pixels, std::int32_t image_height,
                                    std::int32_t image_width, const ImagePreprocessConfig& config) {
    if (image_pixels == nullptr || image_height <= 0 || image_width <= 0)
        throw std::invalid_argument("MetaCLIP 2 source image must be non-empty");
    validate(config);

    const auto height = static_cast<std::size_t>(config.input_image_h);
    const auto width = static_cast<std::size_t>(config.input_image_w);
    const auto resized = resize_pillow_bicubic(image_pixels, image_height, image_width,
                                               config.input_image_h, config.input_image_w);
    const auto area = height * width;
    std::vector<float> pixel_values(area * 3);
    for (std::size_t channel = 0; channel < 3; ++channel) {
        const auto mean = config.image_mean[channel];
        const auto std = config.image_std[channel];
        for (std::size_t pixel = 0; pixel < area; ++pixel)
            pixel_values[channel * area + pixel] = (resized[pixel * 3 + channel] - mean) / std;
    }
    return pixel_values;
}

} // namespace trtmc::metaclip_2
