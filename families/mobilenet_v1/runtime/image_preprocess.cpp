/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/mobilenet_v1/runtime/image_preprocess.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace trtmc::mobilenet_v1 {

namespace detail {

double pillow_bilinear(double value) {
    value = std::abs(value);
    if (value < 1.0)
        return 1.0 - value;
    return 0.0;
}

ImageDims resize_output_size(std::int32_t input_h, std::int32_t input_w,
                             const PreprocessConfig& config) {
    if (!config.do_resize)
        return {input_h, input_w};
    if (config.resize_shortest_edge > 0) {
        const bool width_is_short = input_w <= input_h;
        const std::int64_t short_edge = width_is_short ? input_w : input_h;
        const std::int64_t long_edge = width_is_short ? input_h : input_w;
        const double scaled_long = static_cast<double>(config.resize_shortest_edge) *
                                   static_cast<double>(long_edge) / static_cast<double>(short_edge);
        if (!std::isfinite(scaled_long) || scaled_long < 1.0 ||
            scaled_long > static_cast<double>(std::numeric_limits<std::int32_t>::max())) {
            throw std::invalid_argument("mobilenet_v1 resized dimensions overflow int32");
        }
        const auto new_long = static_cast<std::int32_t>(scaled_long);
        return width_is_short ? ImageDims{new_long, config.resize_shortest_edge}
                              : ImageDims{config.resize_shortest_edge, new_long};
    }
    return {config.resize_height, config.resize_width};
}

TapRange pillow_tap_range(double center, double support, std::int32_t input_size) {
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

namespace {

constexpr std::int32_t kMaxEdge = 4096;
constexpr std::int32_t kMaxInputEdge = 16384;
constexpr std::uint64_t kMaxPixels = 32ULL * 1024 * 1024;
// Adapted from Pillow 13.0.0 src/libImaging/Resample.c (MIT-CMU); see NOTICE.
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
        throw std::runtime_error("mobilenet_v1 Pillow resize coefficient overflowed");
    }
    return static_cast<std::int32_t>(scaled < 0.0 ? scaled - 0.5 : scaled + 0.5);
}

std::vector<PillowSpan> make_pillow_plan(std::int32_t input_size, std::int32_t output_size) {
    if (input_size <= 0 || output_size <= 0 || input_size > kMaxInputEdge ||
        output_size > kMaxInputEdge) {
        throw std::invalid_argument("mobilenet_v1 Pillow resize edge exceeds bound");
    }
    const double scale = static_cast<double>(input_size) / output_size;
    const double filter_scale = std::max(scale, 1.0);
    const double support = kBilinearSupport * filter_scale;
    const double inverse_filter_scale = 1.0 / filter_scale;
    std::vector<PillowSpan> plan(static_cast<std::size_t>(output_size));
    for (std::int32_t output_index = 0; output_index < output_size; ++output_index) {
        const double center = (static_cast<double>(output_index) + 0.5) * scale;
        const auto [first, end] = detail::pillow_tap_range(center, support, input_size);
        if (end <= first)
            throw std::runtime_error("mobilenet_v1 Pillow resize produced empty support");

        std::vector<double> floating(static_cast<std::size_t>(end - first));
        double total = 0.0;
        for (std::int32_t index = first; index < end; ++index) {
            const double weight = detail::pillow_bilinear(
                (static_cast<double>(index) - center + 0.5) * inverse_filter_scale);
            floating[static_cast<std::size_t>(index - first)] = weight;
            total += weight;
        }
        if (!std::isfinite(total) || total == 0.0)
            throw std::runtime_error("mobilenet_v1 Pillow resize has invalid coefficients");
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

std::vector<std::uint8_t> resize_pillow(std::vector<std::uint8_t> image, std::int32_t input_h,
                                        std::int32_t input_w, std::int32_t output_h,
                                        std::int32_t output_w) {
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

std::vector<std::uint8_t> center_crop_uint8(const std::vector<std::uint8_t>& image,
                                            std::int32_t orig_h, std::int32_t orig_w,
                                            std::int32_t crop_h, std::int32_t crop_w) {
    if (orig_h == crop_h && orig_w == crop_w)
        return image;

    std::vector<std::uint8_t> cropped(static_cast<std::size_t>(crop_h) * crop_w * 3U, 0U);
    const std::int32_t src_y0 = orig_h >= crop_h ? (orig_h - crop_h) / 2 : 0;
    const std::int32_t dst_y0 = orig_h >= crop_h ? 0 : (crop_h - orig_h + 1) / 2;
    const std::int32_t copy_h = std::min(orig_h, crop_h);

    const std::int32_t src_x0 = orig_w >= crop_w ? (orig_w - crop_w) / 2 : 0;
    const std::int32_t dst_x0 = orig_w >= crop_w ? 0 : (crop_w - orig_w + 1) / 2;
    const std::int32_t copy_w = std::min(orig_w, crop_w);

    const std::size_t row_bytes = static_cast<std::size_t>(copy_w) * 3U;
    for (std::int32_t row = 0; row < copy_h; ++row) {
        const auto src_offset = (static_cast<std::size_t>(src_y0 + row) * orig_w + src_x0) * 3U;
        const auto dst_offset = (static_cast<std::size_t>(dst_y0 + row) * crop_w + dst_x0) * 3U;
        std::memcpy(cropped.data() + dst_offset, image.data() + src_offset, row_bytes);
    }
    return cropped;
}

void validate(const PreprocessConfig& config) {
    if (config.input_image_h <= 0 || config.input_image_h > kMaxEdge || config.input_image_w <= 0 ||
        config.input_image_w > kMaxEdge) {
        throw std::invalid_argument("mobilenet_v1 input dimensions are out of range");
    }
    if (config.do_resize) {
        const bool by_shortest = config.resize_shortest_edge > 0 &&
                                 config.resize_shortest_edge <= kMaxEdge &&
                                 config.resize_height == 0 && config.resize_width == 0;
        const bool by_hw = config.resize_shortest_edge == 0 && config.resize_height > 0 &&
                           config.resize_height <= kMaxEdge && config.resize_width > 0 &&
                           config.resize_width <= kMaxEdge;
        if (!by_shortest && !by_hw)
            throw std::invalid_argument("mobilenet_v1 resize configuration is invalid");
    }
    if (config.do_center_crop) {
        if (config.crop_height != config.input_image_h ||
            config.crop_width != config.input_image_w) {
            throw std::invalid_argument("mobilenet_v1 crop_size must match engine input size");
        }
    } else if (!config.do_resize || config.resize_height != config.input_image_h ||
               config.resize_width != config.input_image_w) {
        throw std::invalid_argument(
            "mobilenet_v1 requires do_center_crop or explicit HxW resize matching input size");
    }
    if (config.do_rescale) {
        if (!std::isfinite(config.rescale_factor) || config.rescale_factor <= 0.0 ||
            config.rescale_factor > 1.0) {
            throw std::invalid_argument("mobilenet_v1 rescale_factor is out of range");
        }
    }
    if (config.image_mean.size() != 3 || config.image_std.size() != 3)
        throw std::invalid_argument("mobilenet_v1 image mean/std must contain three channels");
    for (float value : config.image_mean) {
        if (!std::isfinite(value) || value < -10.0F || value > 10.0F)
            throw std::invalid_argument("mobilenet_v1 image mean is outside the supported range");
    }
    for (float value : config.image_std) {
        if (!std::isfinite(value) || value < 1e-6F || value > 10.0F)
            throw std::invalid_argument("mobilenet_v1 image std is outside the supported range");
    }
    if (config.do_normalize) {
        const float max_pixel =
            config.do_rescale ? static_cast<float>(255.0 * config.rescale_factor) : 255.0F;
        for (std::size_t channel = 0; channel < 3U; ++channel) {
            const float low = (0.0F - config.image_mean[channel]) / config.image_std[channel];
            const float high = (max_pixel - config.image_mean[channel]) / config.image_std[channel];
            if (!std::isfinite(low) || !std::isfinite(high))
                throw std::invalid_argument("mobilenet_v1 normalization produces nonfinite values");
        }
    }
}

} // namespace

std::vector<float> preprocess_image(const float* image_pixels, std::int32_t image_height,
                                    std::int32_t image_width, const PreprocessConfig& config) {
    if (image_pixels == nullptr || image_height <= 0 || image_width <= 0)
        throw std::invalid_argument("mobilenet_v1 source image must be non-empty");
    validate(config);

    if (image_height > kMaxInputEdge || image_width > kMaxInputEdge)
        throw std::invalid_argument("mobilenet_v1 source image edge exceeds bound");
    const auto resized_dims = detail::resize_output_size(image_height, image_width, config);
    if (resized_dims.height > kMaxInputEdge || resized_dims.width > kMaxInputEdge ||
        static_cast<std::uint64_t>(image_height) * image_width > kMaxPixels ||
        static_cast<std::uint64_t>(resized_dims.height) * resized_dims.width > kMaxPixels ||
        static_cast<std::uint64_t>(image_height) * resized_dims.width > kMaxPixels ||
        static_cast<std::uint64_t>(resized_dims.height) * image_width > kMaxPixels ||
        static_cast<std::uint64_t>(config.input_image_h) * config.input_image_w > kMaxPixels) {
        throw std::invalid_argument("mobilenet_v1 source or resized image exceeds pixel budget");
    }

    std::vector<std::uint8_t> image(static_cast<std::size_t>(image_height) * image_width * 3U);
    std::transform(image_pixels, image_pixels + image.size(), image.begin(), [](float value) {
        if (!std::isfinite(value) || value < 0.0F || value > 1.0F)
            throw std::invalid_argument("mobilenet_v1 expects finite RGB pixels in [0, 1]");
        return static_cast<std::uint8_t>(std::lround(value * 255.0F));
    });

    std::int32_t cur_h = image_height;
    std::int32_t cur_w = image_width;
    if (config.do_resize) {
        image =
            resize_pillow(std::move(image), cur_h, cur_w, resized_dims.height, resized_dims.width);
        cur_h = resized_dims.height;
        cur_w = resized_dims.width;
    }
    if (config.do_center_crop) {
        image = center_crop_uint8(image, cur_h, cur_w, config.crop_height, config.crop_width);
        cur_h = config.crop_height;
        cur_w = config.crop_width;
    }
    if (cur_h != config.input_image_h || cur_w != config.input_image_w)
        throw std::runtime_error("mobilenet_v1 preprocessed image size does not match engine");

    const auto plane = static_cast<std::size_t>(config.input_image_h) * config.input_image_w;
    std::vector<float> pixel_values(3U * plane);
    for (std::size_t index = 0; index < plane; ++index) {
        for (std::size_t channel = 0; channel < 3U; ++channel) {
            const auto byte = image[index * 3U + channel];
            float value =
                config.do_rescale
                    ? static_cast<float>(static_cast<double>(byte) * config.rescale_factor)
                    : static_cast<float>(byte);
            if (config.do_normalize)
                value = (value - config.image_mean[channel]) / config.image_std[channel];
            pixel_values[channel * plane + index] = value;
        }
    }
    return pixel_values;
}

} // namespace trtmc::mobilenet_v1
