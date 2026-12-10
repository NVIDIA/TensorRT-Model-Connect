/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/mobilevitv2/runtime/image_preprocess.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace trtmc {

namespace {

// Pillow's bilinear filter with uint8 rounding at each resize pass.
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

std::vector<PillowSpan> make_pillow_plan(std::int32_t input_size, std::int32_t output_size,
                                         std::int32_t offset, std::int32_t count) {
    const double scale = static_cast<double>(input_size) / output_size;
    const double filter_scale = std::max(scale, 1.0);
    const double support = filter_scale;
    const double inverse_filter_scale = 1.0 / filter_scale;
    std::vector<PillowSpan> plan(static_cast<std::size_t>(count));
    for (std::int32_t output_index = 0; output_index < count; ++output_index) {
        const double center = (static_cast<double>(offset + output_index) + 0.5) * scale;
        const auto first = static_cast<std::int32_t>(std::max(0.0, center - support + 0.5));
        const auto end =
            static_cast<std::int32_t>(std::min<double>(input_size, center + support + 0.5));
        if (end <= first)
            throw std::runtime_error("mobilevitv2 Pillow resize produced empty support");

        auto& span = plan[static_cast<std::size_t>(output_index)];
        span.first = first;
        std::vector<double> floating(static_cast<std::size_t>(end - first));
        double total = 0.0;
        for (std::int32_t index = first; index < end; ++index) {
            const double weight =
                pillow_bilinear((static_cast<double>(index) - center + 0.5) * inverse_filter_scale);
            floating[static_cast<std::size_t>(index - first)] = weight;
            total += weight;
        }
        if (!std::isfinite(total) || total == 0.0)
            throw std::runtime_error("mobilevitv2 Pillow resize has invalid coefficients");
        span.weights.reserve(floating.size());
        for (double weight : floating) {
            const double scaled = weight / total * static_cast<double>(kPillowScale);
            if (!std::isfinite(scaled) ||
                scaled < static_cast<double>(std::numeric_limits<std::int32_t>::min()) ||
                scaled > static_cast<double>(std::numeric_limits<std::int32_t>::max())) {
                throw std::runtime_error("mobilevitv2 Pillow resize coefficient overflowed");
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

std::vector<float> resize_center_crop(const float* source, std::int32_t input_h,
                                      std::int32_t input_w, Mobilevitv2ResizeShape shape,
                                      const Mobilevitv2PreprocessConfig& config) {
    const std::int32_t crop_h = config.input_image_h;
    const std::int32_t crop_w = config.input_image_w;
    const std::int32_t crop_y = (shape.height - crop_h) / 2;
    const std::int32_t crop_x = (shape.width - crop_w) / 2;

    std::vector<std::uint8_t> input(static_cast<std::size_t>(input_h) * input_w * 3U);
    std::transform(source, source + input.size(), input.begin(), [](float value) {
        if (!std::isfinite(value))
            throw std::invalid_argument("mobilevitv2 source pixels must be finite");
        return static_cast<std::uint8_t>(std::lround(std::clamp(value, 0.0F, 1.0F) * 255.0F));
    });

    // The filter coordinates still refer to the full resized image. Evaluate only the
    // columns and rows needed by the crop, keeping Pillow's byte rounding between passes.
    const auto horizontal_plan = make_pillow_plan(input_w, shape.width, crop_x, crop_w);
    auto vertical_plan = make_pillow_plan(input_h, shape.height, crop_y, crop_h);
    const auto first_row = vertical_plan.front().first;
    const auto& last_span = vertical_plan.back();
    const auto end_row = last_span.first + static_cast<std::int32_t>(last_span.weights.size());
    const auto row_stride = static_cast<std::size_t>(crop_w) * 3U;
    std::vector<std::uint8_t> horizontal(static_cast<std::size_t>(end_row - first_row) *
                                         row_stride);
    for (std::int32_t y = first_row; y < end_row; ++y) {
        for (std::int32_t x = 0; x < crop_w; ++x) {
            const auto& span = horizontal_plan[static_cast<std::size_t>(x)];
            for (std::int32_t channel = 0; channel < 3; ++channel) {
                const auto source_offset = static_cast<std::size_t>(y) * input_w * 3U + channel;
                const auto target = static_cast<std::size_t>(y - first_row) * row_stride +
                                    static_cast<std::size_t>(x) * 3U + channel;
                horizontal[target] = apply_pillow_span(input.data() + source_offset, 3, span);
            }
        }
    }

    std::vector<float> output(static_cast<std::size_t>(crop_h) * row_stride);
    for (std::int32_t y = 0; y < crop_h; ++y) {
        auto& span = vertical_plan[static_cast<std::size_t>(y)];
        span.first -= first_row;
        for (std::size_t column = 0; column < row_stride; ++column) {
            const auto value = apply_pillow_span(horizontal.data() + column, row_stride, span);
            output[static_cast<std::size_t>(y) * row_stride + column] =
                static_cast<float>(value) / 255.0F;
        }
    }
    return output;
}

void validate(const Mobilevitv2PreprocessConfig& config) {
    if (config.input_image_h <= 0 || config.input_image_w <= 0)
        throw std::invalid_argument("mobilevitv2 input dimensions must be positive");
    if (config.input_image_h != config.input_image_w)
        throw std::invalid_argument("mobilevitv2 crops to a square, so both sides must match");
    if (config.shortest_edge < config.input_image_h)
        throw std::invalid_argument("mobilevitv2 resize must be at least the crop size");
    if (config.image_mean.size() != 3 || config.image_std.size() != 3)
        throw std::invalid_argument("mobilevitv2 image mean/std must contain three channels");
    for (float value : config.image_std) {
        if (value == 0.0F)
            throw std::invalid_argument("mobilevitv2 image std must be non-zero");
    }
}

} // namespace

Mobilevitv2ResizeShape compute_mobilevitv2_resize_shape(std::int32_t image_height,
                                                        std::int32_t image_width,
                                                        const Mobilevitv2PreprocessConfig& config) {
    if (image_height <= 0 || image_width <= 0)
        throw std::invalid_argument("mobilevitv2 source dimensions must be positive");
    validate(config);

    // The reference scales the shortest edge to shortest_edge and truncates
    // the other - int(), not round(). A 382x640 source resizes to 256x428,
    // where rounding would give 429 and shift every column of the crop.
    const std::int32_t target = config.shortest_edge;
    const std::int32_t shortest = std::min(image_height, image_width);
    const std::int32_t longest = std::max(image_height, image_width);
    const auto scaled_length = static_cast<std::int64_t>(target) * longest / shortest;
    if (scaled_length > std::numeric_limits<std::int32_t>::max())
        throw std::invalid_argument("mobilevitv2 resized dimension exceeds int32 range");
    const auto scaled = static_cast<std::int32_t>(scaled_length);
    if (image_height <= image_width)
        return {target, scaled};
    return {scaled, target};
}

Mobilevitv2SourceTransform
compute_mobilevitv2_source_transform(std::int32_t image_height, std::int32_t image_width,
                                     const Mobilevitv2PreprocessConfig& config) {
    const auto shape = compute_mobilevitv2_resize_shape(image_height, image_width, config);
    // The crop offset floors, matching the reference's centre crop.
    const double crop_y = (shape.height - config.input_image_h) / 2;
    const double crop_x = (shape.width - config.input_image_w) / 2;
    Mobilevitv2SourceTransform transform;
    transform.scale_x = static_cast<double>(shape.width) / image_width;
    transform.scale_y = static_cast<double>(shape.height) / image_height;
    transform.offset_x = -crop_x;
    transform.offset_y = -crop_y;
    return transform;
}

std::vector<float> preprocess_mobilevitv2_image(const float* image_pixels,
                                                std::int32_t image_height, std::int32_t image_width,
                                                const Mobilevitv2PreprocessConfig& config) {
    if (image_pixels == nullptr || image_height <= 0 || image_width <= 0)
        throw std::invalid_argument("mobilevitv2 source image must be non-empty");
    validate(config);

    const auto shape = compute_mobilevitv2_resize_shape(image_height, image_width, config);
    const auto resized = resize_center_crop(image_pixels, image_height, image_width, shape, config);
    const auto plane = static_cast<std::size_t>(config.input_image_h) * config.input_image_w;
    std::vector<float> pixel_values(3U * plane);
    for (std::int32_t y = 0; y < config.input_image_h; ++y) {
        for (std::int32_t x = 0; x < config.input_image_w; ++x) {
            const auto source = (static_cast<std::size_t>(y) * config.input_image_w + x) * 3U;
            for (std::int32_t c = 0; c < 3; ++c) {
                const auto channel = static_cast<std::size_t>(c);
                pixel_values[channel * plane + static_cast<std::size_t>(y) * config.input_image_w +
                             x] = (resized[source + (2U - channel)] - config.image_mean[channel]) /
                                  config.image_std[channel];
            }
        }
    }
    return pixel_values;
}

} // namespace trtmc
