/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/vit_mae/runtime/image_preprocess.h"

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
constexpr std::int32_t kPillowPrecisionBits = 22;
constexpr std::int32_t kMaxImageSide = 8192;
constexpr std::int64_t kMaxImagePixels = 16 * 1024 * 1024;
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

std::vector<PillowSpan> make_pillow_plan(std::int32_t input_size, std::int32_t output_size) {
    const double scale = static_cast<double>(input_size) / output_size;
    const double filter_scale = std::max(scale, 1.0);
    const double inverse_filter_scale = 1.0 / filter_scale;
    std::vector<PillowSpan> plan(static_cast<std::size_t>(output_size));
    for (std::int32_t output_index = 0; output_index < output_size; ++output_index) {
        const double center = (static_cast<double>(output_index) + 0.5) * scale;
        const auto first = static_cast<std::int32_t>(std::max(0.0, center - filter_scale + 0.5));
        const auto end = static_cast<std::int32_t>(
            std::min(static_cast<double>(input_size), center + filter_scale + 0.5));
        if (end <= first)
            throw std::runtime_error("vit_mae Pillow resize produced empty support");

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
            throw std::runtime_error("vit_mae Pillow resize has invalid coefficients");
        span.weights.reserve(floating.size());
        for (double weight : floating) {
            const double scaled = weight / total * static_cast<double>(kPillowScale);
            if (!std::isfinite(scaled) ||
                scaled < static_cast<double>(std::numeric_limits<std::int32_t>::min()) ||
                scaled > static_cast<double>(std::numeric_limits<std::int32_t>::max())) {
                throw std::runtime_error("vit_mae Pillow resize coefficient overflowed");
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
                   source[(span.first + static_cast<std::int32_t>(index)) * stride]) *
               span.weights[index];
    }
    if (sum <= 0)
        return 0;
    return static_cast<std::uint8_t>(std::min<std::int64_t>(sum >> kPillowPrecisionBits, 255));
}

std::vector<std::uint8_t> resize_axis(const std::vector<std::uint8_t>& source, std::int32_t input_h,
                                      std::int32_t input_w, std::int32_t output_size,
                                      bool vertical) {
    const auto plan = make_pillow_plan(vertical ? input_h : input_w, output_size);
    const auto output_h = vertical ? output_size : input_h;
    const auto output_w = vertical ? input_w : output_size;
    const auto stride = vertical ? static_cast<std::size_t>(input_w) * 3U : 3U;
    std::vector<std::uint8_t> result(static_cast<std::size_t>(output_h) * output_w * 3U);
    for (std::int32_t y = 0; y < output_h; ++y) {
        for (std::int32_t x = 0; x < output_w; ++x) {
            const auto& span = plan[vertical ? y : x];
            const auto offset = vertical ? static_cast<std::size_t>(x) * 3U
                                         : static_cast<std::size_t>(y) * input_w * 3U;
            const auto target = (static_cast<std::size_t>(y) * output_w + x) * 3U;
            for (std::size_t channel = 0; channel < 3; ++channel)
                result[target + channel] =
                    apply_pillow_span(source.data() + offset + channel, stride, span);
        }
    }
    return result;
}

bool vertical_first(std::int32_t input_h, std::int32_t input_w, std::int32_t output_h,
                    std::int32_t output_w) {
    // Pillow rounds each pass to bytes, so its choice of the first axis matters.
    const auto shrink_y = static_cast<std::int64_t>(input_h) - output_h;
    const auto shrink_x = static_cast<std::int64_t>(input_w) - output_w;
    return shrink_y > 0 && shrink_y > 2 * shrink_x;
}

std::vector<std::uint8_t> resize_pillow(const float* source, std::int32_t input_h,
                                        std::int32_t input_w, std::int32_t output_h,
                                        std::int32_t output_w) {
    std::vector<std::uint8_t> input(static_cast<std::size_t>(input_h) * input_w * 3U);
    std::transform(source, source + input.size(), input.begin(), [](float value) {
        return static_cast<std::uint8_t>(std::lround(std::clamp(value, 0.0F, 1.0F) * 255.0F));
    });
    if (!vertical_first(input_h, input_w, output_h, output_w)) {
        const auto horizontal = resize_axis(input, input_h, input_w, output_w, false);
        return resize_axis(horizontal, input_h, output_w, output_h, true);
    }
    const auto vertical = resize_axis(input, input_h, input_w, output_h, true);
    return resize_axis(vertical, output_h, input_w, output_w, false);
}

} // namespace

void validate_vit_mae_preprocess(const VitMaePreprocessConfig& config) {
    if (config.input_image_h <= 0 || config.input_image_w <= 0)
        throw std::invalid_argument("vit_mae input dimensions must be positive");
    if (config.input_image_h > kMaxImageSide || config.input_image_w > kMaxImageSide ||
        static_cast<std::int64_t>(config.input_image_h) * config.input_image_w > kMaxImagePixels)
        throw std::invalid_argument("vit_mae target dimensions exceed the preprocessing limit");
    if (config.image_mean.size() != 3 || config.image_std.size() != 3)
        throw std::invalid_argument("vit_mae image mean/std must contain three channels");
    for (std::size_t channel = 0; channel < config.image_mean.size(); ++channel) {
        const auto mean = config.image_mean[channel];
        const auto deviation = config.image_std[channel];
        if (!std::isfinite(mean))
            throw std::invalid_argument("vit_mae image mean must be finite");
        if (!std::isfinite(deviation) || deviation == 0.0F)
            throw std::invalid_argument("vit_mae image std must be finite and nonzero");
        if (!std::isfinite(-mean / deviation) || !std::isfinite((1.0F - mean) / deviation))
            throw std::invalid_argument(
                "vit_mae normalization must cover the pixel range in float32");
    }
    if (config.resample != VitMaeResample::kBilinear)
        throw std::invalid_argument("vit_mae resample must be bilinear (2)");
}

void validate_vit_mae_image_size(std::int32_t height, std::int32_t width,
                                 const VitMaePreprocessConfig& config) {
    if (height <= 0 || width <= 0)
        throw std::invalid_argument("vit_mae source image must be non-empty");
    if (height > kMaxImageSide || width > kMaxImageSide ||
        static_cast<std::int64_t>(height) * width > kMaxImagePixels)
        throw std::invalid_argument("vit_mae source image exceeds the preprocessing limit");
    const auto scratch_pixels =
        vertical_first(height, width, config.input_image_h, config.input_image_w)
            ? static_cast<std::int64_t>(config.input_image_h) * width
            : static_cast<std::int64_t>(height) * config.input_image_w;
    if (scratch_pixels > kMaxImagePixels)
        throw std::invalid_argument("vit_mae resize intermediate exceeds the preprocessing limit");
}

std::vector<float> preprocess_vit_mae_image(const float* image_pixels, std::int32_t image_height,
                                            std::int32_t image_width,
                                            const VitMaePreprocessConfig& config) {
    if (image_pixels == nullptr)
        throw std::invalid_argument("vit_mae source image must be non-empty");
    validate_vit_mae_preprocess(config);
    validate_vit_mae_image_size(image_height, image_width, config);

    // Straight to the target in both axes. There is no shortest-edge rule and
    // no crop to follow it: every pixel of the original is represented,
    // squashed. Preserving the aspect ratio here would feed the tower a
    // different image than the reference saw.
    const auto resized = resize_pillow(image_pixels, image_height, image_width,
                                       config.input_image_h, config.input_image_w);

    const auto plane = static_cast<std::size_t>(config.input_image_h) * config.input_image_w;
    std::vector<float> pixel_values(3U * plane);
    for (std::int32_t y = 0; y < config.input_image_h; ++y) {
        for (std::int32_t x = 0; x < config.input_image_w; ++x) {
            const auto source = (static_cast<std::size_t>(y) * config.input_image_w + x) * 3U;
            for (std::int32_t c = 0; c < 3; ++c) {
                const auto channel = static_cast<std::size_t>(c);
                pixel_values[channel * plane + static_cast<std::size_t>(y) * config.input_image_w +
                             x] = (static_cast<float>(resized[source + channel]) / 255.0F -
                                   config.image_mean[channel]) /
                                  config.image_std[channel];
            }
        }
    }
    return pixel_values;
}

} // namespace trtmc
