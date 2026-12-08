/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/mgp_str/runtime/image_preprocess.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>

namespace trtmc::mgp_str {
namespace {

constexpr std::int32_t kPrecisionBits = 22;
constexpr double kScale = static_cast<double>(std::int64_t{1} << kPrecisionBits);
constexpr std::int64_t kRounding = std::int64_t{1} << (kPrecisionBits - 1);

struct FilterSpan {
    std::int32_t first{0};
    std::vector<std::int32_t> weights;
};

double bilinear_kernel(double x) {
    x = std::abs(x);
    return x < 1.0 ? 1.0 - x : 0.0;
}

double bicubic_kernel(double x) {
    // Pillow's Catmull-Rom cubic filter (a = -0.5).
    x = std::abs(x);
    if (x < 1.0)
        return ((1.5 * x - 2.5) * x) * x + 1.0;
    if (x < 2.0)
        return (((-0.5 * x + 2.5) * x - 4.0) * x) + 2.0;
    return 0.0;
}

std::vector<FilterSpan> build_plan(std::int32_t input_size, std::int32_t output_size,
                                   std::int32_t resample) {
    if (resample != 2 && resample != 3)
        throw std::invalid_argument("mgp_str supports only PIL bilinear (2) or bicubic (3)");
    const double base_support = resample == 3 ? 2.0 : 1.0;
    const double scale = static_cast<double>(input_size) / output_size;
    const double filter_scale = std::max(scale, 1.0);
    const double support = base_support * filter_scale;
    const double inv_filter_scale = 1.0 / filter_scale;

    std::vector<FilterSpan> spans(static_cast<std::size_t>(output_size));
    for (std::int32_t out = 0; out < output_size; ++out) {
        const double center = (out + 0.5) * scale;
        const double raw_first = center - support + 0.5;
        const double raw_end = center + support + 0.5;
        const std::int32_t first = raw_first <= 0.0 ? 0
                                                    : (raw_first >= static_cast<double>(input_size)
                                                           ? input_size
                                                           : static_cast<std::int32_t>(raw_first));
        const std::int32_t end = raw_end <= 0.0 ? 0
                                                : (raw_end >= static_cast<double>(input_size)
                                                       ? input_size
                                                       : static_cast<std::int32_t>(raw_end));
        if (end <= first)
            throw std::runtime_error("mgp_str resize produced an empty filter support");
        std::vector<double> raw(static_cast<std::size_t>(end - first));
        double total = 0.0;
        for (std::int32_t idx = first; idx < end; ++idx) {
            const double arg = (idx - center + 0.5) * inv_filter_scale;
            const double w = resample == 3 ? bicubic_kernel(arg) : bilinear_kernel(arg);
            raw[static_cast<std::size_t>(idx - first)] = w;
            total += w;
        }
        auto& span = spans[static_cast<std::size_t>(out)];
        span.first = first;
        span.weights.reserve(raw.size());
        for (const double w : raw) {
            const double fixed = (total != 0.0 ? w / total : w) * kScale;
            span.weights.push_back(
                static_cast<std::int32_t>(fixed < 0.0 ? fixed - 0.5 : fixed + 0.5));
        }
    }
    return spans;
}

std::uint8_t apply_span(const std::uint8_t* source, std::size_t stride, const FilterSpan& span) {
    std::int64_t sum = kRounding;
    for (std::size_t idx = 0; idx < span.weights.size(); ++idx) {
        sum += static_cast<std::int64_t>(
                   source[(static_cast<std::size_t>(span.first) + idx) * stride]) *
               span.weights[idx];
    }
    if (sum <= 0)
        return 0;
    return static_cast<std::uint8_t>(std::min<std::int64_t>(sum >> kPrecisionBits, 255));
}

std::vector<std::uint8_t> horizontal_pass(const std::uint8_t* rgb, std::int32_t height,
                                          std::int32_t width, std::int32_t output_width,
                                          std::int32_t resample) {
    const auto spans = build_plan(width, output_width, resample);
    const auto rows = static_cast<std::size_t>(height);
    const auto cols = static_cast<std::size_t>(output_width);
    std::vector<std::uint8_t> output(rows * cols * 3);
    for (std::size_t y = 0; y < rows; ++y) {
        const auto* row = rgb + y * static_cast<std::size_t>(width) * 3;
        for (std::size_t x = 0; x < cols; ++x) {
            for (std::size_t c = 0; c < 3; ++c)
                output[(y * cols + x) * 3 + c] = apply_span(row + c, 3, spans[x]);
        }
    }
    return output;
}

std::vector<std::uint8_t> vertical_pass(const std::uint8_t* rgb, std::int32_t height,
                                        std::int32_t width, std::int32_t output_height,
                                        std::int32_t resample) {
    const auto spans = build_plan(height, output_height, resample);
    const auto rows = static_cast<std::size_t>(output_height);
    const auto cols = static_cast<std::size_t>(width);
    std::vector<std::uint8_t> output(rows * cols * 3);
    for (std::size_t y = 0; y < rows; ++y) {
        for (std::size_t x = 0; x < cols; ++x) {
            for (std::size_t c = 0; c < 3; ++c)
                output[(y * cols + x) * 3 + c] = apply_span(rgb + x * 3 + c, cols * 3, spans[y]);
        }
    }
    return output;
}

std::size_t checked_pixels(std::uint32_t height, std::uint32_t width) {
    constexpr std::uint32_t kMaxDim = 1U << 20;
    constexpr std::uint64_t kMaxResizePixels = 16'777'216ULL; // 4096 x 4096
    if (height == 0 || width == 0 || height > kMaxDim || width > kMaxDim ||
        static_cast<std::uint64_t>(height) * width > kMaxResizePixels ||
        static_cast<std::uint64_t>(height) >
            std::numeric_limits<std::size_t>::max() / width / 4 / sizeof(float))
        throw std::invalid_argument("mgp_str image dimensions are empty or overflow host bounds");
    return static_cast<std::size_t>(height) * width;
}

} // namespace

void validate_preprocess_config(const PreprocessConfig& config) {
    if (config.height <= 0 || config.height > 4096 || config.width <= 0 || config.width > 4096)
        throw std::invalid_argument("mgp_str preprocess dimensions must be in [1, 4096]");
    if (config.resample != 2 && config.resample != 3)
        throw std::invalid_argument("mgp_str preprocess resample must be 2 or 3");
    const double max_f32 = static_cast<double>(std::numeric_limits<float>::max());
    if (!std::isfinite(config.rescale_factor) || config.rescale_factor <= 0.0 ||
        config.rescale_factor > max_f32 / 255.0)
        throw std::invalid_argument(
            "mgp_str preprocess rescale_factor must be positive and finite");
    const float rescale_f32 = static_cast<float>(config.rescale_factor);
    const float max_rescaled = static_cast<float>(255.0 * config.rescale_factor);
    if (!std::isfinite(rescale_f32) || rescale_f32 <= 0.0F || !std::isfinite(max_rescaled))
        throw std::invalid_argument(
            "mgp_str preprocess rescale_factor must be positive and finite");
    for (std::size_t c = 0; c < 3; ++c) {
        if (!std::isfinite(config.image_mean[c]) || !std::isfinite(config.image_std[c]))
            throw std::invalid_argument("mgp_str preprocess mean/std must be finite");
        if (config.do_normalize) {
            if (config.image_std[c] <= 0.0F)
                throw std::invalid_argument("mgp_str preprocess image_std must be positive");
            float prev = 0.0F;
            for (int lvl = 0; lvl < 256; ++lvl) {
                const float rescaled = static_cast<float>(lvl * config.rescale_factor);
                const float norm = (rescaled - config.image_mean[c]) / config.image_std[c];
                if (!std::isfinite(norm) ||
                    (lvl > 0 && !((norm - prev) >= std::numeric_limits<float>::min())))
                    throw std::invalid_argument("mgp_str preprocess normalization is degenerate");
                prev = norm;
            }
        }
    }
}

std::vector<std::uint8_t> to_rgb8(const internal::ImageView& image) {
    const auto pixels = checked_pixels(image.height, image.width);
    const auto channels = static_cast<std::size_t>(image.channels);
    if (channels != 1 && channels != 3 && channels != 4)
        throw std::invalid_argument("mgp_str accepts grayscale, RGB, or RGBA images");
    const bool is_float = image.format == internal::ImageFormat::Float32;
    if (!is_float && image.format != internal::ImageFormat::UInt8)
        throw std::invalid_argument("mgp_str accepts uint8 or float32 images");
    const auto elem_bytes = is_float ? sizeof(float) : sizeof(std::uint8_t);
    if (image.data == nullptr || image.byte_size != pixels * channels * elem_bytes)
        throw std::invalid_argument("mgp_str image buffer byte_size does not match dimensions");

    const auto to_level = [&](std::size_t idx) -> std::uint8_t {
        if (!is_float)
            return static_cast<const std::uint8_t*>(image.data)[idx];
        const float value = static_cast<const float*>(image.data)[idx];
        if (!std::isfinite(value) || value < 0.0F || value > 1.0F)
            throw std::invalid_argument("mgp_str float32 pixels must be finite and in [0, 1]");
        // Scale and add half-step in double so values just below (k - 0.5) / 255 do not
        // double-round.
        const double scaled = static_cast<double>(value) * 255.0 + 0.5;
        return static_cast<std::uint8_t>(static_cast<int>(scaled));
    };

    std::vector<std::uint8_t> rgb(pixels * 3);
    for (std::size_t p = 0; p < pixels; ++p) {
        if (is_float && channels == 4)
            (void)to_level(p * 4 + 3);
        for (std::size_t c = 0; c < 3; ++c)
            rgb[p * 3 + c] = to_level(p * channels + (channels == 1 ? 0 : c));
    }
    return rgb;
}

std::vector<std::uint8_t> resize_pillow(const std::uint8_t* rgb, std::int32_t height,
                                        std::int32_t width, std::int32_t output_height,
                                        std::int32_t output_width, std::int32_t resample) {
    if (rgb == nullptr || height <= 0 || width <= 0 || output_height <= 0 || output_width <= 0)
        throw std::invalid_argument(
            "mgp_str resize requires positive dimensions and non-null data");
    if (resample != 2 && resample != 3)
        throw std::invalid_argument("mgp_str resize supports only bilinear (2) or bicubic (3)");
    (void)checked_pixels(static_cast<std::uint32_t>(height), static_cast<std::uint32_t>(width));
    (void)checked_pixels(static_cast<std::uint32_t>(output_height),
                         static_cast<std::uint32_t>(output_width));

    const bool need_h = width != output_width;
    const bool need_v = height != output_height;
    if (!need_h && !need_v) {
        const auto bytes = static_cast<std::size_t>(height) * width * 3;
        return std::vector<std::uint8_t>(rgb, rgb + bytes);
    }
    if (need_h && !need_v)
        return horizontal_pass(rgb, height, width, output_width, resample);
    if (need_v && !need_h)
        return vertical_pass(rgb, height, width, output_height, resample);

    // Reproduces Pillow 13.0.0's two-pass axis ordering (src/libImaging/Resample.c).
    const auto rows_removed = static_cast<std::int64_t>(height) - output_height;
    const auto cols_removed = static_cast<std::int64_t>(width) - output_width;
    if (rows_removed > 0 && rows_removed > 2 * cols_removed) {
        (void)checked_pixels(static_cast<std::uint32_t>(output_height),
                             static_cast<std::uint32_t>(width));
        const auto vertical = vertical_pass(rgb, height, width, output_height, resample);
        return horizontal_pass(vertical.data(), output_height, width, output_width, resample);
    }
    (void)checked_pixels(static_cast<std::uint32_t>(height),
                         static_cast<std::uint32_t>(output_width));
    const auto horizontal = horizontal_pass(rgb, height, width, output_width, resample);
    return vertical_pass(horizontal.data(), height, output_width, output_height, resample);
}

std::vector<float> preprocess(const internal::ImageView& image, const PreprocessConfig& config) {
    validate_preprocess_config(config);
    const auto rgb = to_rgb8(image);
    const auto resized = resize_pillow(rgb.data(), static_cast<std::int32_t>(image.height),
                                       static_cast<std::int32_t>(image.width), config.height,
                                       config.width, config.resample);
    const auto plane = static_cast<std::size_t>(config.height) * config.width;
    std::vector<float> pixel_values(3 * plane);
    for (std::size_t p = 0; p < plane; ++p) {
        for (std::size_t c = 0; c < 3; ++c) {
            float value =
                static_cast<float>(static_cast<double>(resized[p * 3 + c]) * config.rescale_factor);
            if (config.do_normalize)
                value = (value - config.image_mean[c]) / config.image_std[c];
            if (!std::isfinite(value))
                throw std::runtime_error("mgp_str preprocessing produced a non-finite value");
            pixel_values[c * plane + p] = value;
        }
    }
    return pixel_values;
}

} // namespace trtmc::mgp_str
