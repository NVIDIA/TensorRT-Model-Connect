/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/focalnet/runtime/image_preprocess.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace trtmc::focalnet {

namespace {

// Pillow's bilinear resampler, reproduced coefficient for coefficient. The
// reference processor resizes 8-bit pixels with Pillow, and a float resize or a
// differently normalised kernel lands a few least-significant bits away on
// every pixel.
constexpr std::int32_t kPillowPrecisionBits = 22;
constexpr std::int64_t kPillowScale = std::int64_t{1} << kPillowPrecisionBits;
constexpr std::int64_t kPillowRounding = std::int64_t{1} << (kPillowPrecisionBits - 1);
constexpr double kBilinearSupport = 1.0;

struct PillowSpan {
    std::int32_t first{0};
    std::vector<std::int32_t> weights;
};

std::int32_t fixed_point(double weight, double total) {
    const double scaled = weight / total * static_cast<double>(kPillowScale);
    if (!std::isfinite(scaled) ||
        scaled < static_cast<double>(std::numeric_limits<std::int32_t>::min()) ||
        scaled > static_cast<double>(std::numeric_limits<std::int32_t>::max())) {
        throw std::runtime_error("focalnet Pillow resize coefficient overflowed");
    }
    return static_cast<std::int32_t>(scaled < 0.0 ? scaled - 0.5 : scaled + 0.5);
}

std::vector<PillowSpan> make_pillow_plan(std::int32_t input_size, std::int32_t output_size) {
    const double scale = static_cast<double>(input_size) / output_size;
    const double filter_scale = std::max(scale, 1.0);
    const double support = kBilinearSupport * filter_scale;
    // Pillow multiplies by the reciprocal rather than dividing; the two can
    // differ in the last bit of a coefficient.
    const double inverse_filter_scale = 1.0 / filter_scale;
    std::vector<PillowSpan> plan(static_cast<std::size_t>(output_size));
    for (std::int32_t output_index = 0; output_index < output_size; ++output_index) {
        const double center = (static_cast<double>(output_index) + 0.5) * scale;
        const auto [first, end] = detail::pillow_tap_range(center, support, input_size);
        if (end <= first)
            throw std::runtime_error("focalnet Pillow resize produced empty support");

        std::vector<double> floating(static_cast<std::size_t>(end - first));
        double total = 0.0;
        for (std::int32_t index = first; index < end; ++index) {
            const double distance =
                (static_cast<double>(index) - center + 0.5) * inverse_filter_scale;
            const double weight = std::max(1.0 - std::abs(distance), 0.0);
            floating[static_cast<std::size_t>(index - first)] = weight;
            total += weight;
        }
        if (!std::isfinite(total) || total == 0.0)
            throw std::runtime_error("focalnet Pillow resize has invalid coefficients");
        auto& span = plan[static_cast<std::size_t>(output_index)];
        span.first = first;
        span.weights.reserve(floating.size());
        for (double weight : floating)
            span.weights.push_back(fixed_point(weight, total));
    }
    return plan;
}

std::uint8_t apply_pillow_span(const std::uint8_t* source, std::int32_t pixels_per_tap,
                               const PillowSpan& span) {
    std::int64_t sum = kPillowRounding;
    for (std::size_t index = 0; index < span.weights.size(); ++index) {
        const auto tap = span.first + static_cast<std::int32_t>(index);
        sum +=
            static_cast<std::int64_t>(source[detail::pillow_tap_byte_offset(tap, pixels_per_tap)]) *
            span.weights[index];
    }
    if (sum <= 0)
        return 0;
    return static_cast<std::uint8_t>(std::min<std::int64_t>(sum >> kPillowPrecisionBits, 255));
}

// One pass along the rows: [height, input_w, 3] -> [height, output_w, 3], rounded to 8 bits.
std::vector<std::uint8_t> horizontal_pass(const std::vector<std::uint8_t>& image,
                                          std::int32_t height, std::int32_t input_w,
                                          std::int32_t output_w) {
    const auto plan = make_pillow_plan(input_w, output_w);
    std::vector<std::uint8_t> output(static_cast<std::size_t>(height) * output_w * 3U);
    for (std::int32_t y = 0; y < height; ++y) {
        for (std::int32_t x = 0; x < output_w; ++x) {
            const auto& span = plan[static_cast<std::size_t>(x)];
            for (std::int32_t channel = 0; channel < 3; ++channel) {
                const auto source_offset = static_cast<std::size_t>(y) * input_w * 3U + channel;
                const auto target = (static_cast<std::size_t>(y) * output_w + x) * 3U + channel;
                output[target] = apply_pillow_span(image.data() + source_offset, 1, span);
            }
        }
    }
    return output;
}

// One pass along the columns: [input_h, width, 3] -> [output_h, width, 3], rounded to 8 bits.
std::vector<std::uint8_t> vertical_pass(const std::vector<std::uint8_t>& image,
                                        std::int32_t input_h, std::int32_t width,
                                        std::int32_t output_h) {
    const auto plan = make_pillow_plan(input_h, output_h);
    std::vector<std::uint8_t> output(static_cast<std::size_t>(output_h) * width * 3U);
    for (std::int32_t y = 0; y < output_h; ++y) {
        const auto& span = plan[static_cast<std::size_t>(y)];
        for (std::int32_t x = 0; x < width; ++x) {
            for (std::int32_t channel = 0; channel < 3; ++channel) {
                const auto source_offset = static_cast<std::size_t>(x) * 3U + channel;
                const auto target = (static_cast<std::size_t>(y) * width + x) * 3U + channel;
                output[target] = apply_pillow_span(image.data() + source_offset, width, span);
            }
        }
    }
    return output;
}

// Two separable passes, each rounding to 8 bits, in the order Pillow 13 picks:
// the vertical pass runs first when the height shrinks by more than twice as
// many rows as the width loses columns, the horizontal pass first otherwise
// (Pillow 12 and earlier always ran the horizontal pass first). An axis whose
// size does not change is not resampled.
std::vector<std::uint8_t> resize_pillow(const float* source, std::int32_t input_h,
                                        std::int32_t input_w, std::int32_t output_h,
                                        std::int32_t output_w) {
    std::vector<std::uint8_t> image(static_cast<std::size_t>(input_h) * input_w * 3U);
    std::transform(source, source + image.size(), image.begin(), [](float value) {
        if (!std::isfinite(value) || value < 0.0F || value > 1.0F)
            throw std::invalid_argument("focalnet expects finite RGB pixels in [0, 1]");
        return static_cast<std::uint8_t>(std::lround(value * 255.0F));
    });

    const bool horizontal_first =
        !detail::pillow_vertical_pass_first(input_h, input_w, output_h, output_w);
    if (horizontal_first) {
        if (input_w != output_w)
            image = horizontal_pass(image, input_h, input_w, output_w);
        if (input_h != output_h)
            image = vertical_pass(image, input_h, output_w, output_h);
    } else {
        if (input_h != output_h)
            image = vertical_pass(image, input_h, input_w, output_h);
        if (input_w != output_w)
            image = horizontal_pass(image, output_h, input_w, output_w);
    }
    return image;
}

} // namespace

namespace detail {

// Index arithmetic runs in 64 bits: an image's byte offsets, a tap bound before
// its clamp and twice a size difference all leave int32 while every dimension
// still fits it.

TapRange pillow_tap_range(double center, double support, std::int32_t input_size) {
    // Pillow truncates each bound after adding 0.5, then clamps it to the input.
    const auto first =
        std::clamp<std::int64_t>(static_cast<std::int64_t>(center - support + 0.5), 0, input_size);
    const auto end =
        std::clamp<std::int64_t>(static_cast<std::int64_t>(center + support + 0.5), 0, input_size);
    return {static_cast<std::int32_t>(first), static_cast<std::int32_t>(end)};
}

std::size_t pillow_tap_byte_offset(std::int32_t tap, std::int32_t pixels_per_tap) {
    return static_cast<std::size_t>(tap) * static_cast<std::size_t>(pixels_per_tap) * 3U;
}

bool pillow_vertical_pass_first(std::int32_t input_h, std::int32_t input_w, std::int32_t output_h,
                                std::int32_t output_w) {
    const auto rows_lost = static_cast<std::int64_t>(input_h) - output_h;
    const auto columns_lost = static_cast<std::int64_t>(input_w) - output_w;
    return rows_lost > 0 && rows_lost > columns_lost * 2;
}

} // namespace detail

std::vector<float> preprocess_image(const float* image_pixels, std::int32_t image_height,
                                    std::int32_t image_width) {
    if (image_pixels == nullptr || image_height <= 0 || image_width <= 0)
        throw std::invalid_argument("focalnet source image must be non-empty");
    constexpr std::int32_t kResize = 256;
    constexpr std::uint64_t kMaxPixels = 32ULL * 1024 * 1024;
    const auto shortest = std::min(image_height, image_width);
    const auto resized_h = static_cast<std::int64_t>(image_height) * kResize / shortest;
    const auto resized_w = static_cast<std::int64_t>(image_width) * kResize / shortest;
    if (static_cast<std::uint64_t>(image_height) * image_width > kMaxPixels ||
        static_cast<std::uint64_t>(resized_h) * resized_w > kMaxPixels ||
        static_cast<std::uint64_t>(image_height) * resized_w > kMaxPixels ||
        static_cast<std::uint64_t>(image_width) * resized_h > kMaxPixels)
        throw std::invalid_argument("focalnet source or resized image is too large");

    const auto resized =
        resize_pillow(image_pixels, image_height, image_width, static_cast<std::int32_t>(resized_h),
                      static_cast<std::int32_t>(resized_w));
    const auto top = static_cast<std::size_t>((resized_h - kImageSize) / 2);
    const auto left = static_cast<std::size_t>((resized_w - kImageSize) / 2);
    constexpr std::array<float, 3> kMean{0.485F, 0.456F, 0.406F};
    constexpr std::array<float, 3> kStd{0.229F, 0.224F, 0.225F};
    constexpr double kRescale = 1.0 / 255.0;
    constexpr std::size_t kPlane = kImageSize * kImageSize;
    std::vector<float> pixel_values(3 * kPlane);
    for (std::size_t y = 0; y < kImageSize; ++y) {
        for (std::size_t x = 0; x < kImageSize; ++x) {
            const auto input_offset = ((top + y) * resized_w + left + x) * 3;
            for (std::size_t channel = 0; channel < 3; ++channel) {
                const auto value = static_cast<float>(resized[input_offset + channel] * kRescale);
                pixel_values[channel * kPlane + y * kImageSize + x] =
                    (value - kMean[channel]) / kStd[channel];
            }
        }
    }
    return pixel_values;
}

} // namespace trtmc::focalnet
