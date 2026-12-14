/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/video_llava/runtime/media.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace trtmc::video_llava {
namespace {

enum class Resampler { Pillow, Torchvision };

template <typename Weight>
struct FilterSpan {
    int first{0};
    std::vector<Weight> weights;
};

struct ResamplePlan {
    int precision{22};
    std::vector<FilterSpan<int32_t>> spans;
};

double cubic(double value) {
    constexpr double kA = -0.5;
    value = std::abs(value);
    if (value < 1.0)
        return ((kA + 2.0) * value - (kA + 3.0)) * value * value + 1.0;
    if (value < 2.0)
        return ((kA * value - 5.0 * kA) * value + 8.0 * kA) * value - 4.0 * kA;
    return 0.0;
}

std::vector<FilterSpan<double>> make_resize_taps(int input_size, int output_size) {
    const double scale = static_cast<double>(input_size) / output_size;
    const double filter_scale = std::max(scale, 1.0);
    const double support = 2.0 * filter_scale;
    const double inverse_filter_scale = 1.0 / filter_scale;
    std::vector<FilterSpan<double>> taps(static_cast<std::size_t>(output_size));
    for (int32_t output_index = 0; output_index < output_size; ++output_index) {
        const double center = (static_cast<double>(output_index) + 0.5) * scale;
        const auto first = std::max<int32_t>(0, static_cast<int32_t>(center - support + 0.5));
        const auto end =
            std::min<int32_t>(input_size, static_cast<int32_t>(center + support + 0.5));
        if (end <= first)
            throw std::runtime_error("Video-LLaVA bicubic resize produced empty support");
        auto& span = taps[static_cast<std::size_t>(output_index)];
        span.first = first;
        span.weights.reserve(static_cast<std::size_t>(end - first));
        double total = 0.0;
        for (int32_t index = first; index < end; ++index) {
            const double weight =
                cubic((static_cast<double>(index) - center + 0.5) * inverse_filter_scale);
            span.weights.push_back(weight);
            total += weight;
        }
        if (!std::isfinite(total) || total == 0.0)
            throw std::runtime_error("Video-LLaVA bicubic resize has invalid coefficients");
        for (double& weight : span.weights)
            weight /= total;
    }
    return taps;
}

ResamplePlan make_resize_plan(int input_size, int output_size, Resampler resampler) {
    const auto taps = make_resize_taps(input_size, output_size);
    ResamplePlan plan;
    if (resampler == Resampler::Torchvision) {
        // PyTorch chooses a signed 16-bit coefficient precision per resized axis.
        double largest = 0.0;
        for (const auto& span : taps)
            for (const double weight : span.weights)
                largest = std::max(largest, std::abs(weight));
        plan.precision = 0;
        while (plan.precision < 22 &&
               0.5 + largest * static_cast<double>(int64_t{1} << (plan.precision + 1)) <
                   static_cast<double>(1 << 15))
            ++plan.precision;
    }
    const auto quantization_scale = static_cast<double>(int64_t{1} << plan.precision);
    plan.spans.reserve(taps.size());
    for (const auto& row : taps) {
        FilterSpan<int32_t> span{row.first, {}};
        span.weights.reserve(row.weights.size());
        for (const double weight : row.weights)
            span.weights.push_back(static_cast<int32_t>(std::lround(weight * quantization_scale)));
        plan.spans.push_back(std::move(span));
    }
    return plan;
}

uint8_t quantize_resize_sum(int64_t sum, int precision) {
    if (sum <= 0)
        return 0;
    return static_cast<uint8_t>(std::min<int64_t>(sum >> precision, 255));
}

uint8_t apply_resize_span(const uint8_t* source, int stride, const FilterSpan<int32_t>& span,
                          int precision) {
    int64_t sum = int64_t{1} << (precision - 1);
    for (std::size_t index = 0; index < span.weights.size(); ++index)
        sum += static_cast<int64_t>(source[(span.first + static_cast<int>(index)) * stride]) *
               span.weights[index];
    return quantize_resize_sum(sum, precision);
}

using Rgb = std::vector<uint8_t>;

float checked_component(const internal::ImageView& view, std::size_t index) {
    const auto* bytes = static_cast<const uint8_t*>(view.data);
    if (view.format == internal::ImageFormat::UInt8)
        return static_cast<float>(bytes[index]) / 255.0F;
    float value = 0.0F;
    std::memcpy(&value, bytes + index * sizeof(value), sizeof(value));
    if (!std::isfinite(value) || value < 0.0F || value > 1.0F)
        throw std::invalid_argument("Video-LLaVA float image must be finite and in [0, 1]");
    return value;
}

std::size_t validate_image(const internal::ImageView& view) {
    constexpr uint32_t kMaxExtent = 8192U;
    const auto channels = view.channels;
    if (view.data == nullptr || view.height == 0 || view.width == 0 || view.height > kMaxExtent ||
        view.width > kMaxExtent || (channels != 1 && channels != 3 && channels != 4))
        throw std::invalid_argument("Invalid Video-LLaVA image dimensions or channels");
    if (view.format != internal::ImageFormat::UInt8 &&
        view.format != internal::ImageFormat::Float32)
        throw std::invalid_argument("Invalid Video-LLaVA image format");
    const auto pixels = static_cast<std::size_t>(view.height) * view.width;
    const bool floats = view.format == internal::ImageFormat::Float32;
    if (view.byte_size != pixels * channels * (floats ? sizeof(float) : 1U))
        throw std::invalid_argument("Invalid Video-LLaVA image byte size");
    return pixels;
}

void validate_norm(int image_size, const std::array<float, 3>& mean,
                   const std::array<float, 3>& std) {
    if (image_size < 1 || image_size > 512)
        throw std::invalid_argument("Invalid Video-LLaVA target image size");
    for (int c = 0; c < 3; ++c) {
        if (!std::isfinite(mean[static_cast<std::size_t>(c)]) ||
            !std::isfinite(std[static_cast<std::size_t>(c)]) ||
            std[static_cast<std::size_t>(c)] <= 0.0F)
            throw std::invalid_argument("Invalid Video-LLaVA normalization parameters");
    }
}

Rgb rgb8(const internal::ImageView& view) {
    const auto pixels = validate_image(view);
    const auto channels = view.channels;
    const auto* bytes = static_cast<const uint8_t*>(view.data);
    const bool floats = view.format == internal::ImageFormat::Float32;
    Rgb output(pixels * 3);
    for (std::size_t i = 0; i < pixels; ++i) {
        if (floats && channels == 4)
            static_cast<void>(checked_component(view, i * 4 + 3));
        for (unsigned c = 0; c < 3; ++c) {
            const std::size_t index = i * channels + (channels == 1 ? 0 : c);
            output[i * 3 + c] =
                floats ? static_cast<uint8_t>(std::lround(checked_component(view, index) * 255.0F))
                       : bytes[index];
        }
    }
    return output;
}

Rgb resize_axis(const Rgb& source, Size from, Size to, bool horizontal, Resampler resampler) {
    const auto plan = horizontal ? make_resize_plan(from.width, to.width, resampler)
                                 : make_resize_plan(from.height, to.height, resampler);
    const int stride = horizontal ? 3 : from.width * 3;
    Rgb output(static_cast<std::size_t>(to.height) * to.width * 3);
    for (int y = 0; y < to.height; ++y) {
        for (int x = 0; x < to.width; ++x) {
            const std::size_t input_start = horizontal
                                                ? static_cast<std::size_t>(y) * from.width * 3
                                                : static_cast<std::size_t>(x) * 3;
            const std::size_t output_start = (static_cast<std::size_t>(y) * to.width + x) * 3;
            const auto& span = plan.spans[static_cast<std::size_t>(horizontal ? x : y)];
            for (int c = 0; c < 3; ++c)
                output[output_start + c] = apply_resize_span(source.data() + input_start + c,
                                                             stride, span, plan.precision);
        }
    }
    return output;
}

Rgb resize_rgb8(const Rgb& source, Size from, Size to, Resampler resampler) {
    if (from == to)
        return source;
    if (from.width == to.width)
        return resize_axis(source, from, to, false, resampler);
    if (from.height == to.height)
        return resize_axis(source, from, to, true, resampler);
    const int height_reduction = from.height - to.height;
    const int width_reduction = from.width - to.width;
    if (resampler == Resampler::Pillow && height_reduction > 0 &&
        height_reduction > 2 * width_reduction) {
        const Size mid{to.height, from.width};
        return resize_axis(resize_axis(source, from, mid, false, resampler), mid, to, true,
                           resampler);
    }
    const Size mid{from.height, to.width};
    return resize_axis(resize_axis(source, from, mid, true, resampler), mid, to, false, resampler);
}

std::vector<float> resize_float_axis(const std::vector<float>& source, Size from, int extent,
                                     bool horizontal) {
    const int source_extent = horizontal ? from.width : from.height;
    if (source_extent == extent)
        return source;
    const Size to = horizontal ? Size{from.height, extent} : Size{extent, from.width};
    const auto plan = make_resize_taps(source_extent, extent);
    const int stride = horizontal ? 3 : from.width * 3;
    std::vector<float> output(static_cast<std::size_t>(to.height) * to.width * 3);
    for (int y = 0; y < to.height; ++y) {
        for (int x = 0; x < to.width; ++x) {
            const auto& span = plan[static_cast<std::size_t>(horizontal ? x : y)];
            const std::size_t input_start = horizontal
                                                ? static_cast<std::size_t>(y) * from.width * 3
                                                : static_cast<std::size_t>(x) * 3;
            const std::size_t output_start = (static_cast<std::size_t>(y) * to.width + x) * 3;
            for (int c = 0; c < 3; ++c) {
                double sum = 0.0;
                for (std::size_t j = 0; j < span.weights.size(); ++j)
                    sum +=
                        static_cast<double>(source[input_start + (span.first + j) * stride + c]) *
                        span.weights[j];
                output[output_start + c] = static_cast<float>(sum);
            }
        }
    }
    return output;
}

std::vector<float> crop_and_normalize_rgb8(const Rgb& resized, Size resized_size, int crop,
                                           const std::array<float, 3>& mean,
                                           const std::array<float, 3>& std) {
    if (resized_size.height < crop || resized_size.width < crop)
        throw std::runtime_error("Video-LLaVA resized image smaller than crop size");
    const int top = (resized_size.height - crop) / 2;
    const int left = (resized_size.width - crop) / 2;
    std::vector<float> output;
    output.reserve(static_cast<std::size_t>(3) * crop * crop);
    for (int c = 0; c < 3; ++c) {
        const float m = mean[static_cast<std::size_t>(c)];
        const float s = std[static_cast<std::size_t>(c)];
        for (int y = 0; y < crop; ++y) {
            for (int x = 0; x < crop; ++x) {
                const uint8_t value =
                    resized[(static_cast<std::size_t>(y + top) * resized_size.width + (x + left)) *
                                3 +
                            static_cast<std::size_t>(c)];
                const float scaled = static_cast<float>(static_cast<double>(value) / 255.0);
                output.push_back((scaled - m) / s);
            }
        }
    }
    return output;
}

std::vector<float> resize_video_float_and_crop(const internal::ImageView& frame, int image_size,
                                               const std::array<float, 3>& mean,
                                               const std::array<float, 3>& std) {
    const Size original{static_cast<int>(frame.height), static_cast<int>(frame.width)};
    const Size target = shortest_edge_resize_size(original, image_size);
    const std::size_t count = static_cast<std::size_t>(frame.height) * frame.width;
    std::vector<float> rgb(count * 3);
    for (std::size_t i = 0; i < count; ++i) {
        const float alpha = frame.channels == 4 ? checked_component(frame, 4 * i + 3) : 1.0F;
        for (int c = 0; c < 3; ++c) {
            const std::size_t idx = i * frame.channels + (frame.channels == 1 ? 0 : c);
            rgb[i * 3 + c] = (1.0F - alpha) + alpha * checked_component(frame, idx);
        }
    }
    const auto horizontal = resize_float_axis(rgb, original, target.width, true);
    const auto resized =
        resize_float_axis(horizontal, {original.height, target.width}, target.height, false);
    const int top = (target.height - image_size) / 2;
    const int left = (target.width - image_size) / 2;
    std::vector<float> output;
    output.reserve(static_cast<std::size_t>(3) * image_size * image_size);
    for (int c = 0; c < 3; ++c) {
        const float m = mean[static_cast<std::size_t>(c)];
        const float s = std[static_cast<std::size_t>(c)];
        for (int y = 0; y < image_size; ++y) {
            for (int x = 0; x < image_size; ++x) {
                const float value =
                    resized[(static_cast<std::size_t>(y + top) * target.width + (x + left)) * 3 +
                            static_cast<std::size_t>(c)];
                output.push_back((value - m) / s);
            }
        }
    }
    return output;
}

} // namespace

Size shortest_edge_resize_size(Size original, int shortest_edge) {
    constexpr int64_t kMaxResizedPixels = 16777216; // 16M pixels caps pathological aspect ratios
    if (original.height < 1 || original.width < 1 || original.height > 8192 ||
        original.width > 8192 || shortest_edge < 1 || shortest_edge > 512)
        throw std::invalid_argument("Invalid Video-LLaVA resize geometry");
    Size target;
    if (original.width <= original.height) {
        const int new_long = static_cast<int>(
            (static_cast<double>(shortest_edge) * original.height) / original.width);
        target = {new_long, shortest_edge};
    } else {
        const int new_long = static_cast<int>(
            (static_cast<double>(shortest_edge) * original.width) / original.height);
        target = {shortest_edge, new_long};
    }
    if (static_cast<int64_t>(target.height) * target.width > kMaxResizedPixels)
        throw std::invalid_argument("Video-LLaVA resized image area exceeds safety limit");
    return target;
}

bool video_uses_float_resize(Span<const internal::ImageView> frames) {
    bool float_input = false;
    for (const auto& frame : frames) {
        const auto pixels = validate_image(frame);
        float_input |= frame.format == internal::ImageFormat::Float32;
        if (frame.channels == 4) {
            for (std::size_t i = 0; i < pixels; ++i)
                float_input |= checked_component(frame, 4 * i + 3) < 1.0F;
        }
    }
    return float_input;
}

std::vector<float> image_pixels(const internal::ImageView& view, int image_size,
                                const std::array<float, 3>& mean, const std::array<float, 3>& std) {
    validate_norm(image_size, mean, std);
    const auto rgb = rgb8(view);
    const Size original{static_cast<int>(view.height), static_cast<int>(view.width)};
    const Size target = shortest_edge_resize_size(original, image_size);
    const auto resized = resize_rgb8(rgb, original, target, Resampler::Pillow);
    return crop_and_normalize_rgb8(resized, target, image_size, mean, std);
}

std::vector<float> video_frame_pixels(const internal::ImageView& frame, int image_size,
                                      const std::array<float, 3>& mean,
                                      const std::array<float, 3>& std, bool float_resize) {
    validate_norm(image_size, mean, std);
    if (float_resize) {
        validate_image(frame);
        return resize_video_float_and_crop(frame, image_size, mean, std);
    }
    const auto rgb = rgb8(frame);
    const Size original{static_cast<int>(frame.height), static_cast<int>(frame.width)};
    const Size target = shortest_edge_resize_size(original, image_size);
    const auto resized = resize_rgb8(rgb, original, target, Resampler::Torchvision);
    return crop_and_normalize_rgb8(resized, target, image_size, mean, std);
}

} // namespace trtmc::video_llava
