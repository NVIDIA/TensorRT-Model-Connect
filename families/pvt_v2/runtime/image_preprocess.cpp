/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/pvt_v2/runtime/image_preprocess.h"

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

double filter_support(PvtV2Resample resample) {
    return resample == PvtV2Resample::kBicubic ? 2.0 : 1.0;
}

double apply_filter(PvtV2Resample resample, double value) {
    return resample == PvtV2Resample::kBicubic ? pillow_bicubic(value) : pillow_bilinear(value);
}

std::vector<PillowSpan> make_pillow_plan(std::int32_t input_size, std::int32_t output_size,
                                         PvtV2Resample resample) {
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
            throw std::runtime_error("pvt_v2 Pillow resize produced empty support");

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
            throw std::runtime_error("pvt_v2 Pillow resize has invalid coefficients");
        span.weights.reserve(floating.size());
        for (double weight : floating) {
            const double scaled = weight / total * static_cast<double>(kPillowScale);
            if (!std::isfinite(scaled) ||
                scaled < static_cast<double>(std::numeric_limits<std::int32_t>::min()) ||
                scaled > static_cast<double>(std::numeric_limits<std::int32_t>::max())) {
                throw std::runtime_error("pvt_v2 Pillow resize coefficient overflowed");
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

std::vector<std::uint8_t> horizontal_pass(const std::vector<std::uint8_t>& input,
                                          std::int32_t height, std::int32_t input_w,
                                          std::int32_t output_w, PvtV2Resample resample) {
    const auto plan = make_pillow_plan(input_w, output_w, resample);
    std::vector<std::uint8_t> output(static_cast<std::size_t>(height) * output_w * 3U);
    for (std::int32_t y = 0; y < height; ++y) {
        for (std::int32_t x = 0; x < output_w; ++x) {
            const auto& span = plan[static_cast<std::size_t>(x)];
            for (std::int32_t channel = 0; channel < 3; ++channel) {
                const auto source = static_cast<std::size_t>(y) * input_w * 3U + channel;
                const auto target = (static_cast<std::size_t>(y) * output_w + x) * 3U + channel;
                output[target] = apply_pillow_span(input.data() + source, 3, span);
            }
        }
    }
    return output;
}

std::vector<std::uint8_t> vertical_pass(const std::vector<std::uint8_t>& input,
                                        std::int32_t input_h, std::int32_t width,
                                        std::int32_t output_h, PvtV2Resample resample) {
    const auto plan = make_pillow_plan(input_h, output_h, resample);
    std::vector<std::uint8_t> output(static_cast<std::size_t>(output_h) * width * 3U);
    for (std::int32_t y = 0; y < output_h; ++y) {
        const auto& span = plan[static_cast<std::size_t>(y)];
        for (std::int32_t x = 0; x < width; ++x) {
            for (std::int32_t channel = 0; channel < 3; ++channel) {
                const auto source = static_cast<std::size_t>(x) * 3U + channel;
                const auto target = (static_cast<std::size_t>(y) * width + x) * 3U + channel;
                output[target] = apply_pillow_span(input.data() + source, width * 3, span);
            }
        }
    }
    return output;
}

std::vector<std::uint8_t> resize_pillow(const float* source, std::int32_t input_h,
                                        std::int32_t input_w, std::int32_t output_h,
                                        std::int32_t output_w, PvtV2Resample resample) {
    std::vector<std::uint8_t> image(static_cast<std::size_t>(input_h) * input_w * 3U);
    std::transform(source, source + image.size(), image.begin(), [](float value) {
        return static_cast<std::uint8_t>(std::lround(std::clamp(value, 0.0F, 1.0F) * 255.0F));
    });

    // Pillow 13 rounds every pass to 8 bits, so changing pass order can change pixels.
    const bool vertical_first = input_h > output_h && input_h - output_h > 2 * (input_w - output_w);
    if (vertical_first) {
        image = vertical_pass(image, input_h, input_w, output_h, resample);
        if (input_w != output_w)
            image = horizontal_pass(image, output_h, input_w, output_w, resample);
    } else {
        if (input_w != output_w)
            image = horizontal_pass(image, input_h, input_w, output_w, resample);
        if (input_h != output_h)
            image = vertical_pass(image, input_h, output_w, output_h, resample);
    }
    return image;
}

} // namespace

void validate_pvt_v2_preprocess(const PvtV2PreprocessConfig& config) {
    if (config.input_image_h <= 0 || config.input_image_h > 224 || config.input_image_w <= 0 ||
        config.input_image_w > 224)
        throw std::invalid_argument("pvt_v2 target dimensions must be in [1, 224]");
    if (config.image_mean.size() != 3 || config.image_std.size() != 3)
        throw std::invalid_argument("pvt_v2 image mean/std must contain three channels");
    for (const auto value : config.image_mean) {
        if (!std::isfinite(value) || value < -4.0F || value > 4.0F)
            throw std::invalid_argument("pvt_v2 image mean must be finite and in [-4, 4]");
    }
    for (const auto value : config.image_std) {
        if (!std::isfinite(value) || value < 1e-6F || value > 4.0F)
            throw std::invalid_argument("pvt_v2 image std must be finite and in [1e-6, 4]");
    }
    if (config.resample != PvtV2Resample::kBilinear && config.resample != PvtV2Resample::kBicubic)
        throw std::invalid_argument("pvt_v2 supports bilinear and bicubic resize only");
}

std::vector<float> preprocess_pvt_v2_image(const float* image_pixels, std::int32_t image_height,
                                           std::int32_t image_width,
                                           const PvtV2PreprocessConfig& config) {
    if (image_pixels == nullptr || image_height <= 0 || image_width <= 0)
        throw std::invalid_argument("pvt_v2 source image must be non-empty");
    if (image_height > 8192 || image_width > 8192 ||
        static_cast<std::int64_t>(image_height) * image_width > 16777216)
        throw std::invalid_argument(
            "pvt_v2 source image dimensions exceed the preprocessing limit");
    validate_pvt_v2_preprocess(config);
    const auto count = static_cast<std::size_t>(image_height) * image_width * 3;
    if (!std::all_of(image_pixels, image_pixels + count,
                     [](float value) { return std::isfinite(value); }))
        throw std::invalid_argument("pvt_v2 source image must contain finite RGB values");

    // Straight to the target in both axes. There is no shortest-edge rule and
    // no crop to follow it: every pixel of the original is represented,
    // squashed. Preserving the aspect ratio here would feed the tower a
    // different image than the reference saw.
    const auto resized = resize_pillow(image_pixels, image_height, image_width,
                                       config.input_image_h, config.input_image_w, config.resample);

    const auto plane = static_cast<std::size_t>(config.input_image_h) * config.input_image_w;
    std::vector<float> pixel_values(3U * plane);
    for (std::int32_t y = 0; y < config.input_image_h; ++y) {
        for (std::int32_t x = 0; x < config.input_image_w; ++x) {
            const auto source = (static_cast<std::size_t>(y) * config.input_image_w + x) * 3;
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
