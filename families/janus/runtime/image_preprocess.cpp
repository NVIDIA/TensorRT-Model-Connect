/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/janus/runtime/image_preprocess.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace trtmc::janus {

namespace {

// Pillow's resampler, reproduced coefficient for coefficient. The reference
// processor resamples with PIL, and a float resize or a differently
// normalised kernel lands a few least-significant bits away on every pixel.
//
// Both bilinear and bicubic filters use Pillow's integer rounding.
constexpr std::uint64_t kMaxResizePixels = 32ULL * 1024 * 1024;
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

double filter_support(JanusResample resample) {
    return resample == JanusResample::kBicubic ? 2.0 : 1.0;
}

double apply_filter(JanusResample resample, double value) {
    return resample == JanusResample::kBicubic ? pillow_bicubic(value) : pillow_bilinear(value);
}

std::vector<PillowSpan> make_pillow_plan(std::int32_t input_size, std::int32_t output_size,
                                         JanusResample resample) {
    const double scale = static_cast<double>(input_size) / output_size;
    const double filter_scale = std::max(scale, 1.0);
    const double support = filter_support(resample) * filter_scale;
    const double inverse_filter_scale = 1.0 / filter_scale;
    std::vector<PillowSpan> plan(static_cast<std::size_t>(output_size));
    for (std::int32_t output_index = 0; output_index < output_size; ++output_index) {
        const double center = (static_cast<double>(output_index) + 0.5) * scale;
        const auto first =
            std::max<std::int32_t>(0, static_cast<std::int32_t>(center - support + 0.5));
        const auto end =
            std::min<std::int32_t>(input_size, static_cast<std::int32_t>(center + support + 0.5));
        if (end <= first)
            throw std::runtime_error("janus Pillow resize produced empty support");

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
            throw std::runtime_error("janus Pillow resize has invalid coefficients");
        span.weights.reserve(floating.size());
        for (double weight : floating) {
            const double scaled = weight / total * static_cast<double>(kPillowScale);
            if (!std::isfinite(scaled) ||
                scaled < static_cast<double>(std::numeric_limits<std::int32_t>::min()) ||
                scaled > static_cast<double>(std::numeric_limits<std::int32_t>::max())) {
                throw std::runtime_error("janus Pillow resize coefficient overflowed");
            }
            span.weights.push_back(
                static_cast<std::int32_t>(scaled < 0.0 ? scaled - 0.5 : scaled + 0.5));
        }
    }
    return plan;
}

std::uint8_t apply_pillow_span(const std::uint8_t* source, std::size_t stride,
                               const PillowSpan& span) {
    std::int64_t sum = kPillowRounding;
    for (std::size_t index = 0; index < span.weights.size(); ++index) {
        const auto offset = (static_cast<std::size_t>(span.first) + index) * stride;
        sum += static_cast<std::int64_t>(source[offset]) * span.weights[index];
    }
    if (sum <= 0)
        return 0;
    return static_cast<std::uint8_t>(std::min<std::int64_t>(sum >> kPillowPrecisionBits, 255));
}

std::vector<float> resize_pillow(const float* source, std::int32_t input_h, std::int32_t input_w,
                                 std::int32_t output_h, std::int32_t output_w,
                                 JanusResample resample) {
    std::vector<std::uint8_t> input(static_cast<std::size_t>(input_h) * input_w * 3U);
    std::transform(source, source + input.size(), input.begin(), [](float value) {
        if (!std::isfinite(value))
            throw std::invalid_argument("janus source pixels must be finite");
        return static_cast<std::uint8_t>(std::lround(std::clamp(value, 0.0F, 1.0F) * 255.0F));
    });

    const auto horizontal_plan = make_pillow_plan(input_w, output_w, resample);
    std::vector<std::uint8_t> horizontal(static_cast<std::size_t>(input_h) * output_w * 3U);
    for (std::int32_t y = 0; y < input_h; ++y) {
        for (std::int32_t x = 0; x < output_w; ++x) {
            const auto& span = horizontal_plan[static_cast<std::size_t>(x)];
            for (std::int32_t channel = 0; channel < 3; ++channel) {
                const auto source_offset = static_cast<std::size_t>(y) * input_w * 3U + channel;
                const auto target = (static_cast<std::size_t>(y) * output_w + x) * 3U + channel;
                horizontal[target] = apply_pillow_span(input.data() + source_offset, 3, span);
            }
        }
    }

    const auto vertical_plan = make_pillow_plan(input_h, output_h, resample);
    std::vector<float> output(static_cast<std::size_t>(output_h) * output_w * 3U);
    for (std::int32_t y = 0; y < output_h; ++y) {
        const auto& span = vertical_plan[static_cast<std::size_t>(y)];
        for (std::int32_t x = 0; x < output_w; ++x) {
            for (std::int32_t channel = 0; channel < 3; ++channel) {
                const auto source_offset = static_cast<std::size_t>(x) * 3U + channel;
                const auto target = (static_cast<std::size_t>(y) * output_w + x) * 3U + channel;
                output[target] = static_cast<float>(apply_pillow_span(
                                     horizontal.data() + source_offset,
                                     static_cast<std::size_t>(output_w) * 3, span)) /
                                 255.0F;
            }
        }
    }
    return output;
}

void validate(const JanusPreprocessConfig& config) {
    if (config.input_image_h <= 0 || config.input_image_h != config.input_image_w ||
        config.min_size <= 0 || config.min_size > config.input_image_h)
        throw std::invalid_argument("janus requires a square target and valid minimum side");
    if (config.image_mean != std::vector<float>{0.5F, 0.5F, 0.5F} ||
        config.image_std != std::vector<float>{0.5F, 0.5F, 0.5F} ||
        config.resample != JanusResample::kBicubic)
        throw std::invalid_argument("janus requires the checkpoint bicubic RGB normalization");
}

std::int32_t round_ties_even(double value) {
    const auto lower = static_cast<std::int32_t>(std::floor(value));
    const auto fraction = value - lower;
    return lower + (fraction > 0.5 || (fraction == 0.5 && lower % 2 != 0) ? 1 : 0);
}

} // namespace

JanusResizeShape compute_janus_resize_shape(std::int32_t height, std::int32_t width,
                                            const JanusPreprocessConfig& config) {
    validate(config);
    if (height <= 0 || width <= 0)
        throw std::invalid_argument("janus source image must be non-empty");
    const double ratio = static_cast<double>(config.input_image_h) / std::max(height, width);
    JanusResizeShape shape;
    shape.height = std::max(round_ties_even(height * ratio), config.min_size);
    shape.width = std::max(round_ties_even(width * ratio), config.min_size);
    if (static_cast<std::uint64_t>(height) * width > kMaxResizePixels ||
        static_cast<std::uint64_t>(height) * shape.width > kMaxResizePixels ||
        static_cast<std::uint64_t>(config.input_image_h) * config.input_image_w > kMaxResizePixels)
        throw std::invalid_argument("janus image exceeds the resize pixel limit");
    shape.pad_top = (config.input_image_h - shape.height) / 2;
    shape.pad_left = (config.input_image_w - shape.width) / 2;
    return shape;
}

std::vector<float> preprocess_janus_image(const float* image_pixels, std::int32_t image_height,
                                          std::int32_t image_width,
                                          const JanusPreprocessConfig& config) {
    if (!image_pixels)
        throw std::invalid_argument("janus source image must be non-empty");
    const auto shape = compute_janus_resize_shape(image_height, image_width, config);
    const auto resized = resize_pillow(image_pixels, image_height, image_width, shape.height,
                                       shape.width, config.resample);
    const auto plane = static_cast<std::size_t>(config.input_image_h) * config.input_image_w;
    std::vector<float> output(3 * plane);
    for (std::int32_t channel = 0; channel < 3; ++channel) {
        const float background =
            (127.0F / 255.0F - config.image_mean[channel]) / config.image_std[channel];
        std::fill(output.begin() + channel * plane, output.begin() + (channel + 1) * plane,
                  background);
        for (std::int32_t y = 0; y < shape.height; ++y) {
            for (std::int32_t x = 0; x < shape.width; ++x) {
                const auto source = (static_cast<std::size_t>(y) * shape.width + x) * 3 + channel;
                const auto target =
                    channel * plane +
                    static_cast<std::size_t>(y + shape.pad_top) * config.input_image_w + x +
                    shape.pad_left;
                output[target] =
                    (resized[source] - config.image_mean[channel]) / config.image_std[channel];
            }
        }
    }
    return output;
}

} // namespace trtmc::janus
