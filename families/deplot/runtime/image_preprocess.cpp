/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/deplot/runtime/image_preprocess.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace trtmc::deplot {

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

double filter_support(Resample resample) {
    return resample == Resample::kBicubic ? 2.0 : 1.0;
}

double apply_filter(Resample resample, double value) {
    return resample == Resample::kBicubic ? pillow_bicubic(value) : pillow_bilinear(value);
}

std::vector<PillowSpan> make_pillow_plan(std::int32_t input_size, std::int32_t output_size,
                                         Resample resample) {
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
            throw std::runtime_error("deplot Pillow resize produced empty support");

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
            throw std::runtime_error("deplot Pillow resize has invalid coefficients");
        span.weights.reserve(floating.size());
        for (double weight : floating) {
            const double scaled = weight / total * static_cast<double>(kPillowScale);
            if (!std::isfinite(scaled) ||
                scaled < static_cast<double>(std::numeric_limits<std::int32_t>::min()) ||
                scaled > static_cast<double>(std::numeric_limits<std::int32_t>::max())) {
                throw std::runtime_error("deplot Pillow resize coefficient overflowed");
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
                                 Resample resample) {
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
                                 Resample resample) {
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

struct FloatSpan {
    std::int32_t first{0};
    std::vector<float> weights;
};

std::vector<FloatSpan> float_bilinear_plan(std::int32_t input, std::int32_t output) {
    // PyTorch constructs antialiasing coefficients in the input's floating
    // type. Preserve its intermediate rounding and reciprocal multiplication.
    const float scale = static_cast<float>(input) / output;
    const float support = std::max(scale, 1.0F);
    const float inverse = scale >= 1.0 ? 1.0 / scale : 1.0;
    std::vector<FloatSpan> plan(output);
    for (std::int32_t index = 0; index < output; ++index) {
        const float center = (index + 0.5) * scale;
        const auto first = std::max(0, static_cast<std::int32_t>(center - support + 0.5));
        const auto end = std::min(input, static_cast<std::int32_t>(center + support + 0.5));
        const auto count = std::clamp(end - first, 0, static_cast<std::int32_t>(std::ceil(support)) * 2 + 1);
        auto& span = plan[index];
        span.first = first;
        std::vector<float> values(count);
        float total = 0;
        for (std::int32_t source = first; source < first + count; ++source) {
            const float distance = (source - center + 0.5) * inverse;
            const float value = std::max(0.0F, 1.0F - std::abs(distance));
            values[source - first] = value;
            total += value;
        }
        if (total <= 0)
            throw std::runtime_error("deplot empty floating resize support");
        for (const auto value : values)
            span.weights.push_back(static_cast<float>(value / total));
    }
    return plan;
}

std::vector<float> resize_float(const std::vector<float>& input, std::int32_t input_h,
                                std::int32_t input_w, std::int32_t output_h, std::int32_t output_w) {
    const auto horizontal_plan = float_bilinear_plan(input_w, output_w);
    const auto vertical_plan = float_bilinear_plan(input_h, output_h);
    std::vector<float> horizontal(static_cast<std::size_t>(input_h) * output_w * 3);
    for (std::int32_t y = 0; y < input_h; ++y)
        for (std::int32_t x = 0; x < output_w; ++x)
            for (std::int32_t channel = 0; channel < 3; ++channel) {
                const auto& span = horizontal_plan[x];
                float sum = 0;
                for (std::size_t index = 0; index < span.weights.size(); ++index)
                    sum += input[(static_cast<std::size_t>(y) * input_w + span.first + index) * 3 + channel] * span.weights[index];
                horizontal[(static_cast<std::size_t>(y) * output_w + x) * 3 + channel] = sum;
            }
    std::vector<float> output(static_cast<std::size_t>(output_h) * output_w * 3);
    for (std::int32_t y = 0; y < output_h; ++y)
        for (std::int32_t x = 0; x < output_w; ++x)
            for (std::int32_t channel = 0; channel < 3; ++channel) {
                const auto& span = vertical_plan[y];
                float sum = 0;
                for (std::size_t index = 0; index < span.weights.size(); ++index)
                    sum += horizontal[((static_cast<std::size_t>(span.first) + index) * output_w + x) * 3 + channel] * span.weights[index];
                output[(static_cast<std::size_t>(y) * output_w + x) * 3 + channel] = sum;
            }
    return output;
}

} // namespace

ImageFeatures preprocess(const float* image, std::int32_t height, std::int32_t width,
                         const PreprocessConfig& config) {
    if (!image || height <= 0 || width <= 0 || height > 8192 || width > 8192)
        throw std::invalid_argument("deplot requires a nonempty RGB image with dimensions at most 8192");
    const auto source_count = static_cast<std::size_t>(height) * width * 3;
    if (!std::all_of(image, image + source_count, [](float x) { return std::isfinite(x) && x >= 0 && x <= 1; }))
        throw std::invalid_argument("deplot requires finite RGB pixels in [0, 1]");
    if (config.max_patches <= 0 || config.patch_size <= 0 || config.header_width <= 0 || config.header_height <= 0 ||
        config.header.size() != static_cast<std::size_t>(config.header_width) * config.header_height * 3)
        throw std::invalid_argument("deplot invalid header or patch geometry");
    const auto combined_w = std::max(width, config.header_width);
    const auto image_h = static_cast<std::int64_t>(height * (static_cast<double>(combined_w) / width));
    const auto header_h = static_cast<std::int64_t>(config.header_height * (static_cast<double>(combined_w) / config.header_width));
    if (image_h <= 0 || header_h <= 0 || image_h + header_h > 32768)
        throw std::invalid_argument("deplot rendered image exceeds supported geometry");
    const auto combined_h = static_cast<std::int32_t>(image_h + header_h);
    std::vector<float> header(config.header.size());
    std::transform(config.header.begin(), config.header.end(), header.begin(), [](auto value) { return static_cast<float>(value) / 255; });
    auto header_pixels = resize_pillow(header.data(), config.header_height, config.header_width,
                                        static_cast<std::int32_t>(header_h), combined_w, Resample::kBicubic);
    auto image_pixels = resize_pillow(image, height, width, static_cast<std::int32_t>(image_h), combined_w, Resample::kBicubic);
    header_pixels.insert(header_pixels.end(), image_pixels.begin(), image_pixels.end());
    auto& values = header_pixels;
    double sum = 0;
    for (auto& value : values) {
        value = std::round(value * 255);
        sum += value;
    }
    const double exact_mean = sum / values.size();
    double squared = 0;
    for (const auto value : values)
        squared += (value - exact_mean) * (value - exact_mean);
    const float mean = static_cast<float>(exact_mean);
    const float stddev = static_cast<float>(std::max(std::sqrt(squared / values.size()), 1.0 / std::sqrt(values.size())));
    for (auto& value : values)
        value = (value - mean) / stddev;
    const auto patch = config.patch_size;
    const double scale = std::sqrt(config.max_patches * (static_cast<double>(patch) / combined_h) *
                                   (static_cast<double>(patch) / combined_w));
    const auto rows = std::clamp(static_cast<std::int32_t>(std::floor(scale * combined_h / patch)), 1, config.max_patches);
    const auto columns = std::clamp(static_cast<std::int32_t>(std::floor(scale * combined_w / patch)), 1, config.max_patches);
    if (rows > config.max_patches / columns)
        throw std::runtime_error("deplot patch grid exceeds the bundle capacity");
    const auto resized = resize_float(values, combined_h, combined_w, rows * patch, columns * patch);
    const auto depth = static_cast<std::size_t>(patch) * patch * 3 + 2;
    ImageFeatures result;
    result.patches.resize(static_cast<std::size_t>(config.max_patches) * depth);
    result.mask.resize(config.max_patches);
    for (std::int32_t row = 0; row < rows; ++row)
        for (std::int32_t column = 0; column < columns; ++column) {
            const auto index = row * columns + column;
            result.mask[index] = 1;
            auto* output = result.patches.data() + static_cast<std::size_t>(index) * depth;
            *output++ = static_cast<float>(row + 1);
            *output++ = static_cast<float>(column + 1);
            for (std::int32_t y = 0; y < patch; ++y)
                for (std::int32_t x = 0; x < patch; ++x)
                    for (std::int32_t channel = 0; channel < 3; ++channel)
                        *output++ = resized[(static_cast<std::size_t>(row * patch + y) * columns * patch + column * patch + x) * 3 + channel];
        }
    return result;
}

} // namespace trtmc::deplot
