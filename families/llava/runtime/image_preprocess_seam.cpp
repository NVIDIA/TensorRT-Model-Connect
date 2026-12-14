/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/llava/runtime/image_preprocess_seam.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace trtmc {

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

std::vector<PillowSpan> make_pillow_plan(std::int32_t input_size, std::int32_t output_size,
                                         std::int32_t crop_size) {
    const double scale = static_cast<double>(input_size) / output_size;
    const double filter_scale = std::max(scale, 1.0);
    const double support = 2.0 * filter_scale;
    const double inverse_filter_scale = 1.0 / filter_scale;
    // Use the full resize scale and the processor's floor-rounded crop offset.
    // Positions outside the center crop never contribute to the result.
    const auto start = (output_size - crop_size) / 2;
    std::vector<PillowSpan> plan(static_cast<std::size_t>(crop_size));
    for (std::int32_t output_index = 0; output_index < crop_size; ++output_index) {
        const double center = (static_cast<double>(start + output_index) + 0.5) * scale;
        const auto first = static_cast<std::int32_t>(
            std::clamp(center - support + 0.5, 0.0, static_cast<double>(input_size)));
        const auto end = static_cast<std::int32_t>(
            std::clamp(center + support + 0.5, 0.0, static_cast<double>(input_size)));
        if (end <= first)
            throw std::runtime_error("llava Pillow resize produced empty support");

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
            throw std::runtime_error("llava Pillow resize has invalid coefficients");
        span.weights.reserve(floating.size());
        for (double weight : floating) {
            const double scaled = weight / total * static_cast<double>(kPillowScale);
            if (!std::isfinite(scaled) ||
                scaled < static_cast<double>(std::numeric_limits<std::int32_t>::min()) ||
                scaled > static_cast<double>(std::numeric_limits<std::int32_t>::max())) {
                throw std::runtime_error("llava Pillow resize coefficient overflowed");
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
        sum += static_cast<std::int64_t>(
                   source[(static_cast<std::size_t>(span.first) + index) * stride]) *
               span.weights[index];
    }
    if (sum <= 0)
        return 0;
    return static_cast<std::uint8_t>(std::min<std::int64_t>(sum >> kPillowPrecisionBits, 255));
}

std::vector<float> resize_pillow_bicubic(const float* source, std::int32_t input_h,
                                         std::int32_t input_w, LlavaResizeShape resized,
                                         std::int32_t output_h, std::int32_t output_w) {
    std::vector<std::uint8_t> input(static_cast<std::size_t>(input_h) * input_w * 3U);
    std::transform(source, source + input.size(), input.begin(), [](float value) {
        return static_cast<std::uint8_t>(std::lround(std::clamp(value, 0.0F, 1.0F) * 255.0F));
    });

    const auto horizontal_plan = make_pillow_plan(input_w, resized.width, output_w);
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

    const auto vertical_plan = make_pillow_plan(input_h, resized.height, output_h);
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

void validate(const LlavaClipConfig& config) {
    if (config.input_image_h <= 0 || config.input_image_w <= 0)
        throw std::invalid_argument("llava input dimensions must be positive");
    if (config.image_mean.size() != 3 || config.image_std.size() != 3)
        throw std::invalid_argument("llava image mean/std must contain three channels");
    for (float value : config.image_std) {
        if (value == 0.0F)
            throw std::invalid_argument("llava image std must be non-zero");
    }
}

} // namespace

LlavaResizeShape compute_llava_resize_shape(std::int32_t image_height, std::int32_t image_width,
                                            const LlavaClipConfig& config) {
    if (image_height <= 0 || image_width <= 0 || image_height > 8192 || image_width > 8192)
        throw std::invalid_argument("llava expects an image with 1 to 8192 pixels per side");
    validate(config);
    if (config.input_image_h > 8192 || config.input_image_h != config.input_image_w)
        throw std::invalid_argument("llava crops to a square, so both sides must match");

    // The reference scales the shortest edge to the crop size and truncates the
    // other edge - int(), not round(). A 300x400 source resizes to 224x298,
    // where rounding would give 299 and shift every column of the crop.
    const std::int32_t target = config.input_image_h;
    const std::int32_t shortest = std::min(image_height, image_width);
    const std::int32_t longest = std::max(image_height, image_width);
    const auto extent = static_cast<std::int64_t>(target) * longest / shortest;
    if (extent > std::numeric_limits<std::int32_t>::max())
        throw std::invalid_argument("LLaVA resized image dimensions exceed the supported range");
    const auto scaled = static_cast<std::int32_t>(extent);
    if (image_height <= image_width)
        return {target, scaled};
    return {scaled, target};
}

std::vector<float> preprocess_llava_image(const float* image_pixels, std::int32_t image_height,
                                          std::int32_t image_width, const LlavaClipConfig& config) {
    if (image_pixels == nullptr || image_height <= 0 || image_width <= 0)
        throw std::invalid_argument("llava source image must be non-empty");
    validate(config);

    const auto shape = compute_llava_resize_shape(image_height, image_width, config);
    const auto resized = resize_pillow_bicubic(image_pixels, image_height, image_width, shape,
                                               config.input_image_h, config.input_image_w);
    const auto plane = static_cast<std::size_t>(config.input_image_h) * config.input_image_w;
    std::vector<float> pixel_values(3U * plane);
    for (std::int32_t y = 0; y < config.input_image_h; ++y) {
        for (std::int32_t x = 0; x < config.input_image_w; ++x) {
            const auto source = (static_cast<std::size_t>(y) * config.input_image_w + x) * 3;
            for (std::int32_t c = 0; c < 3; ++c) {
                const auto channel = static_cast<std::size_t>(c);
                pixel_values[channel * plane + static_cast<std::size_t>(y) * config.input_image_w +
                             x] = (resized[source + channel] - config.image_mean[channel]) /
                                  config.image_std[channel];
            }
        }
    }
    return pixel_values;
}

} // namespace trtmc
