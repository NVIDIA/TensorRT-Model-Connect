/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/bridgetower/runtime/image_preprocess.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>

namespace trtmc::bridgetower {
namespace {

// 8-bit bicubic resampling adapted from Pillow 13.0.0 src/libImaging/Resample.c; see NOTICE.
constexpr std::int32_t kPillowPrecisionBits = 22;
constexpr std::int64_t kPillowScale = std::int64_t{1} << kPillowPrecisionBits;
constexpr std::int64_t kPillowRounding = std::int64_t{1} << (kPillowPrecisionBits - 1);
constexpr double kBicubicSupport = 2.0;
constexpr std::uint64_t kMaximumSamples = std::uint64_t{1} << 33U;

struct PillowSpan {
    std::int32_t first{0};
    std::vector<std::int32_t> weights;
};

double pillow_cubic(double value) {
    constexpr double kA = -0.5;
    value = std::abs(value);
    if (value < 1.0) {
        return ((kA + 2.0) * value - (kA + 3.0)) * value * value + 1.0;
    }
    if (value < 2.0) {
        return ((kA * value - 5.0 * kA) * value + 8.0 * kA) * value - 4.0 * kA;
    }
    return 0.0;
}

std::vector<PillowSpan> make_pillow_plan(std::int32_t input_size, std::int32_t output_size) {
    const double scale = static_cast<double>(input_size) / output_size;
    const double filter_scale = std::max(scale, 1.0);
    const double support = kBicubicSupport * filter_scale;
    const double inverse_filter_scale = 1.0 / filter_scale;
    std::vector<PillowSpan> plan(static_cast<std::size_t>(output_size));
    for (std::int32_t output_index = 0; output_index < output_size; ++output_index) {
        const double center = (static_cast<double>(output_index) + 0.5) * scale;
        const auto clip = [input_size](double value) {
            return static_cast<std::int32_t>(
                std::min(std::max(value, 0.0), static_cast<double>(input_size)));
        };
        const std::int32_t first = clip(center - support + 0.5);
        const std::int32_t end = clip(center + support + 0.5);
        if (end <= first) {
            throw std::runtime_error("bridgetower Pillow resize produced an empty support");
        }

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
        if (!std::isfinite(total) || total == 0.0) {
            throw std::runtime_error("bridgetower Pillow resize has invalid coefficients");
        }
        span.weights.reserve(floating.size());
        for (const double weight : floating) {
            const double scaled = weight / total * static_cast<double>(kPillowScale);
            if (!std::isfinite(scaled) ||
                scaled < static_cast<double>(std::numeric_limits<std::int32_t>::min()) ||
                scaled > static_cast<double>(std::numeric_limits<std::int32_t>::max())) {
                throw std::runtime_error("bridgetower Pillow resize coefficient overflowed");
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
        const std::size_t offset = (static_cast<std::size_t>(span.first) + index) * stride;
        sum += static_cast<std::int64_t>(source[offset]) * span.weights[index];
    }
    if (sum <= 0) {
        return 0;
    }
    return static_cast<std::uint8_t>(std::min<std::int64_t>(sum >> kPillowPrecisionBits, 255));
}

std::vector<std::uint8_t> horizontal_pass(const std::vector<std::uint8_t>& input,
                                          std::int32_t height, std::int32_t input_w,
                                          std::int32_t output_w) {
    const auto plan = make_pillow_plan(input_w, output_w);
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
                                        std::int32_t output_h) {
    const auto plan = make_pillow_plan(input_h, output_h);
    std::vector<std::uint8_t> output(static_cast<std::size_t>(output_h) * width * 3U);
    for (std::int32_t y = 0; y < output_h; ++y) {
        const auto& span = plan[static_cast<std::size_t>(y)];
        for (std::int32_t x = 0; x < width; ++x) {
            for (std::int32_t channel = 0; channel < 3; ++channel) {
                const auto source = static_cast<std::size_t>(x) * 3U + channel;
                const auto target = (static_cast<std::size_t>(y) * width + x) * 3U + channel;
                output[target] = apply_pillow_span(input.data() + source,
                                                   static_cast<std::size_t>(width) * 3U, span);
            }
        }
    }
    return output;
}

// Pillow 13.0.0 ImagingResampleInner pass order; see NOTICE.
bool horizontal_first(std::int32_t input_h, std::int32_t input_w, std::int32_t output_h,
                      std::int32_t output_w) {
    const std::int64_t height_shrink = std::int64_t{input_h} - output_h;
    const std::int64_t width_shrink = std::int64_t{input_w} - output_w;
    return !(height_shrink > 0 && height_shrink > width_shrink * 2);
}

std::vector<std::uint8_t> resize_pillow_bicubic(const float* source, std::int32_t input_h,
                                                std::int32_t input_w, std::int32_t output_h,
                                                std::int32_t output_w) {
    std::vector<std::uint8_t> input(static_cast<std::size_t>(input_h) * input_w * 3U);
    // Decoded RGB8 contract: multiply in double and round to the nearest 8-bit integer so
    // every decoded k/255.0F byte level round-trips losslessly and off-grid samples round to
    // their true nearest byte (e.g. 0.7F -> 178, exact tie 0.5F -> 128).
    std::transform(source, source + input.size(), input.begin(), [](float value) {
        if (!std::isfinite(value) || value < 0.0F || value > 1.0F) {
            throw std::invalid_argument(
                "bridgetower source image samples must be finite and in [0, 1]");
        }
        return static_cast<std::uint8_t>(std::lround(static_cast<double>(value) * 255.0));
    });
    if (horizontal_first(input_h, input_w, output_h, output_w)) {
        return vertical_pass(horizontal_pass(input, input_h, input_w, output_w), input_h, output_w,
                             output_h);
    }
    return horizontal_pass(vertical_pass(input, input_h, input_w, output_h), output_h, input_w,
                           output_w);
}

std::int32_t floor_div2(std::int32_t value) {
    return value >= 0 ? value / 2 : (value - 1) / 2;
}

std::int32_t ceil_div2(std::int32_t value) {
    return (value + 1) / 2;
}

// Matches transformers.image_transforms.center_crop on HWC uint8 arrays, padding with zeros
// when either resized edge is smaller than crop_size.
std::vector<std::uint8_t> center_crop_uint8(const std::vector<std::uint8_t>& input,
                                            std::int32_t orig_h, std::int32_t orig_w,
                                            std::int32_t crop_h, std::int32_t crop_w) {
    std::int32_t top = floor_div2(orig_h - crop_h);
    std::int32_t left = floor_div2(orig_w - crop_w);
    std::vector<std::uint8_t> out(static_cast<std::size_t>(crop_h) * crop_w * 3U, 0U);

    if (top >= 0 && top + crop_h <= orig_h && left >= 0 && left + crop_w <= orig_w) {
        for (std::int32_t y = 0; y < crop_h; ++y) {
            const std::size_t src_row =
                (static_cast<std::size_t>(top + y) * orig_w + static_cast<std::size_t>(left)) * 3U;
            const std::size_t dst_row = static_cast<std::size_t>(y) * crop_w * 3U;
            std::copy_n(input.data() + src_row, static_cast<std::size_t>(crop_w) * 3U,
                        out.data() + dst_row);
        }
        return out;
    }

    const std::int32_t new_h = std::max(crop_h, orig_h);
    const std::int32_t new_w = std::max(crop_w, orig_w);
    const std::int32_t top_pad = ceil_div2(new_h - orig_h);
    const std::int32_t left_pad = ceil_div2(new_w - orig_w);
    const std::int32_t crop_top = std::max<std::int32_t>(0, top + top_pad);
    const std::int32_t crop_left = std::max<std::int32_t>(0, left + left_pad);

    for (std::int32_t y = 0; y < crop_h; ++y) {
        const std::int32_t src_y = crop_top + y - top_pad;
        if (src_y < 0 || src_y >= orig_h) {
            continue;
        }
        for (std::int32_t x = 0; x < crop_w; ++x) {
            const std::int32_t src_x = crop_left + x - left_pad;
            if (src_x < 0 || src_x >= orig_w) {
                continue;
            }
            const std::size_t src =
                (static_cast<std::size_t>(src_y) * orig_w + static_cast<std::size_t>(src_x)) * 3U;
            const std::size_t dst =
                (static_cast<std::size_t>(y) * crop_w + static_cast<std::size_t>(x)) * 3U;
            out[dst] = input[src];
            out[dst + 1U] = input[src + 1U];
            out[dst + 2U] = input[src + 2U];
        }
    }
    return out;
}

} // namespace

ResizeShape compute_resize_shape(std::int32_t input_h, std::int32_t input_w,
                                 std::int32_t shortest_edge, std::int32_t size_divisor) {
    if (input_h <= 0 || input_w <= 0) {
        throw std::invalid_argument("bridgetower source dimensions must be positive");
    }
    if (shortest_edge <= 0 || size_divisor <= 0) {
        throw std::invalid_argument("bridgetower shortest_edge and size_divisor must be positive");
    }
    const double shorter = static_cast<double>(shortest_edge);
    const double longer =
        static_cast<double>(static_cast<std::int64_t>((1333.0 / 800.0) * shorter));
    const double scale = shorter / static_cast<double>(std::min(input_h, input_w));

    double new_h = 0.0;
    double new_w = 0.0;
    if (input_h < input_w) {
        new_h = shorter;
        new_w = scale * static_cast<double>(input_w);
    } else {
        new_h = scale * static_cast<double>(input_h);
        new_w = shorter;
    }
    if (std::max(new_h, new_w) > longer) {
        const double cap_scale = longer / std::max(new_h, new_w);
        new_h *= cap_scale;
        new_w *= cap_scale;
    }

    const double rounded_h = std::floor(new_h + 0.5);
    const double rounded_w = std::floor(new_w + 0.5);
    if (!std::isfinite(rounded_h) || !std::isfinite(rounded_w) ||
        rounded_h > static_cast<double>(std::numeric_limits<std::int32_t>::max()) ||
        rounded_w > static_cast<double>(std::numeric_limits<std::int32_t>::max())) {
        throw std::invalid_argument("bridgetower resize dimensions overflow int32");
    }
    const std::int32_t out_h = (static_cast<std::int32_t>(rounded_h) / size_divisor) * size_divisor;
    const std::int32_t out_w = (static_cast<std::int32_t>(rounded_w) / size_divisor) * size_divisor;
    if (out_h <= 0 || out_w <= 0) {
        throw std::invalid_argument(
            "bridgetower image aspect ratio collapses to zero after size_divisor rounding");
    }
    return {out_h, out_w};
}

std::vector<float> preprocess_image(const float* image_pixels, std::int32_t image_height,
                                    std::int32_t image_width, const PreprocessConfig& config) {
    if (image_pixels == nullptr || image_height <= 0 || image_width <= 0) {
        throw std::invalid_argument("bridgetower source image must be non-empty");
    }
    if (config.resample != 3) {
        throw std::invalid_argument("bridgetower supports bicubic resize (3) only");
    }
    if (config.crop_size <= 0 || config.shortest_edge <= 0 || config.size_divisor <= 0) {
        throw std::invalid_argument("bridgetower preprocess dimensions must be positive");
    }
    if (!std::isfinite(config.rescale_factor) || config.rescale_factor <= 0.0F) {
        throw std::invalid_argument("bridgetower rescale_factor must be positive and finite");
    }
    for (std::size_t c = 0; c < 3; ++c) {
        if (!std::isfinite(config.image_mean[c]) || !std::isfinite(config.image_std[c]) ||
            config.image_std[c] <= 0.0F) {
            throw std::invalid_argument("bridgetower image mean/std must be finite with std > 0");
        }
    }

    const auto shape =
        compute_resize_shape(image_height, image_width, config.shortest_edge, config.size_divisor);
    const auto input_samples =
        static_cast<std::uint64_t>(image_height) * static_cast<std::uint64_t>(image_width) * 3U;
    const auto resized_samples =
        static_cast<std::uint64_t>(shape.height) * static_cast<std::uint64_t>(shape.width) * 3U;
    const auto cropped_samples = static_cast<std::uint64_t>(config.crop_size) *
                                 static_cast<std::uint64_t>(config.crop_size) * 3U;
    if (input_samples > kMaximumSamples || resized_samples > kMaximumSamples ||
        cropped_samples > kMaximumSamples) {
        throw std::invalid_argument("bridgetower image exceeds maximum supported sample count");
    }

    const auto resized =
        resize_pillow_bicubic(image_pixels, image_height, image_width, shape.height, shape.width);
    const auto cropped =
        center_crop_uint8(resized, shape.height, shape.width, config.crop_size, config.crop_size);

    const std::size_t plane =
        static_cast<std::size_t>(config.crop_size) * static_cast<std::size_t>(config.crop_size);
    std::vector<float> pixel_values(3U * plane);
    for (std::int32_t y = 0; y < config.crop_size; ++y) {
        for (std::int32_t x = 0; x < config.crop_size; ++x) {
            const std::size_t idx =
                static_cast<std::size_t>(y) * static_cast<std::size_t>(config.crop_size) +
                static_cast<std::size_t>(x);
            const std::size_t src = idx * 3U;
            for (std::size_t c = 0; c < 3; ++c) {
                const float rescaled = static_cast<float>(cropped[src + c]) * config.rescale_factor;
                pixel_values[c * plane + idx] =
                    (rescaled - config.image_mean[c]) / config.image_std[c];
            }
        }
    }
    return pixel_values;
}

} // namespace trtmc::bridgetower
