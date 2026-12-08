/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/vivit/runtime/image_preprocess.h"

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
// This checkpoint asks for **bilinear** (resample=2), where the other image
// families in this repo reproduce bicubic. Only two things differ between
// them - the kernel and its support radius - so both are built from the same
// plan here rather than keeping a second, silently divergent copy.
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

double filter_support(VivitResample resample) {
    return resample == VivitResample::kBicubic ? 2.0 : 1.0;
}

double apply_filter(VivitResample resample, double value) {
    return resample == VivitResample::kBicubic ? pillow_bicubic(value) : pillow_bilinear(value);
}

std::vector<PillowSpan> make_pillow_plan(std::int32_t input_size, std::int32_t output_size,
                                         VivitResample resample) {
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
            throw std::runtime_error("vivit Pillow resize produced empty support");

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
            throw std::runtime_error("vivit Pillow resize has invalid coefficients");
        span.weights.reserve(floating.size());
        for (double weight : floating) {
            const double scaled = weight / total * static_cast<double>(kPillowScale);
            if (!std::isfinite(scaled) ||
                scaled < static_cast<double>(std::numeric_limits<std::int32_t>::min()) ||
                scaled > static_cast<double>(std::numeric_limits<std::int32_t>::max())) {
                throw std::runtime_error("vivit Pillow resize coefficient overflowed");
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

std::vector<float> resize_pillow(const float* source, std::int32_t input_h, std::int32_t input_w,
                                 std::int32_t output_h, std::int32_t output_w,
                                 VivitResample resample) {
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

} // namespace

std::vector<float> preprocess_vivit_image(const float* pixels, std::int32_t height,
                                          std::int32_t width) {
    if (!pixels || height <= 0 || width <= 0 || height > 8192 || width > 8192)
        throw std::invalid_argument("vivit frames must have dimensions in [1,8192]");
    const auto count = static_cast<std::size_t>(height) * width * 3;
    if (!std::all_of(pixels, pixels + count,
                     [](float x) { return std::isfinite(x) && x >= 0 && x <= 1; }))
        throw std::invalid_argument("vivit RGB float pixels must be finite and in [0,1]");
    const auto shortest = std::min(height, width);
    const auto resized_h = height <= width ? 256 : static_cast<int>(256LL * height / shortest);
    const auto resized_w = width <= height ? 256 : static_cast<int>(256LL * width / shortest);
    if (resized_h > 16384 || resized_w > 16384)
        throw std::invalid_argument("vivit frame aspect ratio exceeds the supported resize extent");
    const auto resized =
        resize_pillow(pixels, height, width, resized_h, resized_w, VivitResample::kBilinear);
    const int top = (resized_h - 224) / 2, left = (resized_w - 224) / 2;
    std::vector<float> result(3 * 224 * 224);
    for (int c = 0; c < 3; ++c)
        for (int y = 0; y < 224; ++y)
            for (int x = 0; x < 224; ++x) {
                const float byte =
                    std::round(resized[((y + top) * resized_w + x + left) * 3 + c] * 255.F);
                result[(c * 224 + y) * 224 + x] =
                    static_cast<float>(static_cast<double>(byte) * (1.0 / 127.5)) - 1.F;
            }
    return result;
}

} // namespace trtmc
