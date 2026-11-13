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
                                         GitResample resample) {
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

std::uint8_t apply_pillow_span(const std::uint8_t* source, std::int32_t stride,
                               const PillowSpan& span) {
    std::int64_t sum = kPillowRounding;
    for (std::size_t index = 0; index < span.weights.size(); ++index) {
        sum += static_cast<std::int64_t>(
                   source[(span.first + static_cast<std::int32_t>(index)) * stride]) *
               span.weights[index];
    }
    if (sum <= 0)
        return 0;
    return static_cast<std::uint8_t>(std::min<std::int64_t>(sum >> kPillowPrecisionBits, 255));
}

std::vector<float> resize_horizontal_first(const float* source, std::int32_t input_h, std::int32_t input_w,
                                 std::int32_t output_h, std::int32_t output_w,
                                 GitResample resample) {
    std::vector<std::uint8_t> input(static_cast<std::size_t>(input_h) * input_w * 3U);
    std::transform(source, source + input.size(), input.begin(), [](float value) {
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
                                     horizontal.data() + source_offset, output_w * 3, span)) /
                                 255.0F;
            }
        }
    }
    return output;
}

std::vector<float> resize_pillow(const float* source, std::int32_t input_h, std::int32_t input_w,
                                 std::int32_t output_h, std::int32_t output_w,
                                 GitResample resample) {
    // Pillow's resampler chooses the first axis from the shrink in each
    // dimension. The intermediate image uses bytes, so pass order changes
    // rounding even though the underlying filter is separable.
    const auto shrink_y = static_cast<std::int64_t>(input_h) - output_h;
    const auto shrink_x = static_cast<std::int64_t>(input_w) - output_w;
    if (shrink_y <= 0 || shrink_y <= 2 * shrink_x)
        return resize_horizontal_first(source, input_h, input_w, output_h, output_w, resample);
    std::vector<float> transposed(static_cast<std::size_t>(input_h) * input_w * 3U);
    for (std::int32_t y = 0; y < input_h; ++y)
        for (std::int32_t x = 0; x < input_w; ++x)
            for (std::int32_t channel = 0; channel < 3; ++channel)
                transposed[(static_cast<std::size_t>(x) * input_h + y) * 3U + channel] =
                    source[(static_cast<std::size_t>(y) * input_w + x) * 3U + channel];
    const auto resized = resize_horizontal_first(transposed.data(), input_w, input_h,
                                                  output_w, output_h, resample);
    std::vector<float> output(static_cast<std::size_t>(output_h) * output_w * 3U);
    for (std::int32_t y = 0; y < output_h; ++y)
        for (std::int32_t x = 0; x < output_w; ++x)
            for (std::int32_t channel = 0; channel < 3; ++channel)
                output[(static_cast<std::size_t>(y) * output_w + x) * 3U + channel] =
                    resized[(static_cast<std::size_t>(x) * output_h + y) * 3U + channel];
    return output;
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

std::vector<float> preprocess_git_image(const float* image_pixels, std::int32_t image_height,
                                        std::int32_t image_width,
                                        const GitPreprocessConfig& config) {
    if (image_pixels == nullptr || image_height <= 0 || image_width <= 0)
        throw std::invalid_argument("git source image must be non-empty");
    validate(config);

    const auto shortest = std::min(image_height, image_width);
    const auto longest = std::max(image_height, image_width);
    const auto scaled_longest = static_cast<std::int32_t>(
        static_cast<std::int64_t>(config.shortest_edge) * longest / shortest);
    const auto resized_h = image_height <= image_width ? config.shortest_edge : scaled_longest;
    const auto resized_w = image_width <= image_height ? config.shortest_edge : scaled_longest;
    if (resized_h < config.input_image_h || resized_w < config.input_image_w)
        throw std::invalid_argument("git resized image cannot cover its center crop");
    const auto resized = resize_pillow(image_pixels, image_height, image_width,
                                       resized_h, resized_w, config.resample);
    const auto crop_y = (resized_h - config.input_image_h) / 2;
    const auto crop_x = (resized_w - config.input_image_w) / 2;

    const auto plane = static_cast<std::size_t>(config.input_image_h) * config.input_image_w;
    std::vector<float> pixel_values(3U * plane);
    for (std::int32_t y = 0; y < config.input_image_h; ++y) {
        for (std::int32_t x = 0; x < config.input_image_w; ++x) {
            const auto source = static_cast<std::size_t>(((crop_y + y) * resized_w + crop_x + x) * 3);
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
