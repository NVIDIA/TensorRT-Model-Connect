/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/dinov3/runtime/image_preprocess.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace trtmc {
namespace {

struct BilinearSpan {
    int32_t first{0};
    std::vector<float> weights;
};

void validate_preprocess_config(const Dinov3PreprocessConfig& config) {
    if (config.input_image_h <= 0 || config.input_image_w <= 0)
        throw std::invalid_argument("DINOv3 input dimensions must be positive");
    if (config.image_mean.size() != 3 || config.image_std.size() != 3)
        throw std::invalid_argument("DINOv3 image mean/std must contain three channels");
    for (float value : config.image_mean)
        if (!std::isfinite(value))
            throw std::invalid_argument("DINOv3 image mean must be finite");
    for (float value : config.image_std) {
        if (!std::isfinite(value) || value == 0.0F)
            throw std::invalid_argument("DINOv3 image std must be finite and non-zero");
    }
}

std::vector<BilinearSpan> make_bilinear_spans(int32_t input_size, int32_t output_size) {
    const double scale = static_cast<double>(input_size) / output_size;
    const double filter_scale = std::max(scale, 1.0);
    const double support = filter_scale;
    const double inverse_filter_scale = 1.0 / filter_scale;
    std::vector<BilinearSpan> spans(static_cast<std::size_t>(output_size));

    for (int32_t output_index = 0; output_index < output_size; ++output_index) {
        const double center = (static_cast<double>(output_index) + 0.5) * scale;
        const int32_t first = static_cast<int32_t>(
            std::clamp(center - support + 0.5, 0.0, static_cast<double>(input_size)));
        const int32_t end = static_cast<int32_t>(
            std::clamp(center + support + 0.5, 0.0, static_cast<double>(input_size)));
        auto& span = spans[static_cast<std::size_t>(output_index)];
        span.first = first;
        span.weights.resize(static_cast<std::size_t>(end - first));

        double weight_sum = 0.0;
        for (int32_t input_index = first; input_index < end; ++input_index) {
            const double distance =
                std::abs((static_cast<double>(input_index) - center + 0.5) * inverse_filter_scale);
            const double weight = distance < 1.0 ? 1.0 - distance : 0.0;
            span.weights[static_cast<std::size_t>(input_index - first)] =
                static_cast<float>(weight);
            weight_sum += weight;
        }
        for (float& weight : span.weights)
            weight = static_cast<float>(static_cast<double>(weight) / weight_sum);
    }
    return spans;
}

float unit_sample(float x) {
    return x;
}
float unit_sample(std::uint8_t x) {
    return static_cast<float>(x) / 255.0F;
}

template <class Sample>
float apply_bilinear_span(const Sample* input, std::size_t stride, const BilinearSpan& span) {
    float result = 0.0F;
    for (std::size_t i = 0; i < span.weights.size(); ++i) {
        result += unit_sample(input[(static_cast<std::size_t>(span.first) + i) * stride]) *
                  span.weights[i];
    }
    return result;
}

template <class Sample>
std::vector<float> vertical_resize(const Sample* input, int32_t input_h, int32_t output_h,
                                   int32_t width) {
    const auto stride = static_cast<std::size_t>(width) * 3;
    std::vector<float> output(static_cast<std::size_t>(output_h) * stride);
    if (input_h == output_h) {
        std::transform(input, input + output.size(), output.begin(),
                       [](auto x) { return unit_sample(x); });
        return output;
    }
    const auto spans = make_bilinear_spans(input_h, output_h);
    for (int32_t y = 0; y < output_h; ++y) {
        const auto& span = spans[static_cast<std::size_t>(y)];
        for (std::size_t x = 0; x < stride; ++x)
            output[static_cast<std::size_t>(y) * stride + x] =
                apply_bilinear_span(input + x, stride, span);
    }
    return output;
}

template <class Sample>
void horizontal_row(const Sample* input, const std::vector<BilinearSpan>& spans, float* output) {
    for (std::size_t x = 0; x < spans.size(); ++x)
        for (std::size_t c = 0; c < 3; ++c)
            output[3 * x + c] = apply_bilinear_span(input + c, 3, spans[x]);
}

template <class Sample>
std::vector<float> resize_torchvision_bilinear_rgb(const Sample* input, int32_t input_h,
                                                   int32_t input_w, int32_t output_h,
                                                   int32_t output_w) {
    if (input_w == output_w)
        return vertical_resize(input, input_h, output_h, output_w);
    const auto spans = make_bilinear_spans(input_w, output_w);
    const auto input_stride = static_cast<std::size_t>(input_w) * 3;
    const auto output_stride = static_cast<std::size_t>(output_w) * 3;
    if (input_w < output_w && input_h > output_h) {
        // A horizontally expanded intermediate would exceed both images. Accumulate each filtered
        // scanline into the output while keeping torchvision's horizontal-then-vertical order.
        const auto vertical = make_bilinear_spans(input_h, output_h);
        std::vector<float> output(static_cast<std::size_t>(output_h) * output_stride);
        std::vector<float> row(output_stride);
        for (std::size_t y = 0; y < vertical.size(); ++y) {
            auto* destination = output.data() + y * output_stride;
            const auto& span = vertical[y];
            for (std::size_t i = 0; i < span.weights.size(); ++i) {
                const auto source_y = static_cast<std::size_t>(span.first) + i;
                horizontal_row(input + source_y * input_stride, spans, row.data());
                for (std::size_t x = 0; x < output_stride; ++x)
                    destination[x] += row[x] * span.weights[i];
            }
        }
        return output;
    }
    std::vector<float> horizontal(static_cast<std::size_t>(input_h) * output_stride);
    for (std::size_t y = 0; y < static_cast<std::size_t>(input_h); ++y)
        horizontal_row(input + y * input_stride, spans, horizontal.data() + y * output_stride);
    if (input_h == output_h)
        return horizontal;
    return vertical_resize(horizontal.data(), input_h, output_h, output_w);
}

} // namespace

template <class Sample>
static std::vector<float> preprocess(const Sample* image_pixels, int32_t image_height,
                                     int32_t image_width, const Dinov3PreprocessConfig& config) {
    if (image_pixels == nullptr || image_height <= 0 || image_width <= 0)
        throw std::invalid_argument("DINOv3 source image must be non-empty");
    validate_preprocess_config(config);

    const auto float_limit = std::vector<float>{}.max_size();
    if (static_cast<std::size_t>(config.input_image_h) > float_limit / 3 / config.input_image_w ||
        static_cast<std::size_t>(image_height) > float_limit / 3 / config.input_image_w)
        throw std::invalid_argument("DINOv3 resampled image dimensions exceed storage limits");
    const int32_t output_h = config.input_image_h;
    const int32_t output_w = config.input_image_w;
    const auto resized = resize_torchvision_bilinear_rgb(image_pixels, image_height, image_width,
                                                         output_h, output_w);

    const auto output_plane = static_cast<std::size_t>(output_h) * output_w;
    std::vector<float> pixel_values(3U * output_plane);
    for (int32_t y = 0; y < output_h; ++y) {
        for (int32_t x = 0; x < output_w; ++x) {
            const auto pixel_idx = static_cast<std::size_t>(y) * output_w + x;
            const auto src_idx = pixel_idx * 3;
            for (int32_t c = 0; c < 3; ++c) {
                const auto channel = static_cast<std::size_t>(c);
                pixel_values[channel * output_plane + pixel_idx] =
                    (resized[src_idx + channel] - config.image_mean[channel]) /
                    config.image_std[channel];
            }
        }
    }
    return pixel_values;
}

std::vector<float> preprocess_dinov3_image(const float* pixels, int32_t h, int32_t w,
                                           const Dinov3PreprocessConfig& config) {
    return preprocess(pixels, h, w, config);
}
std::vector<float> preprocess_dinov3_rgb8(const std::uint8_t* pixels, int32_t h, int32_t w,
                                          const Dinov3PreprocessConfig& config) {
    return preprocess(pixels, h, w, config);
}
} // namespace trtmc
