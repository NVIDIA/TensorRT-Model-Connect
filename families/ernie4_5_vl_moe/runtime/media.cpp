/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/ernie4_5_vl_moe/runtime/media.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace trtmc::ernie4_5_vl_moe {
namespace {

constexpr int kPatch = 14;
constexpr int kFactor = 2 * kPatch;
constexpr int kPrecision = 22;
constexpr int64_t kScale = int64_t{1} << kPrecision;

using Pixels = std::vector<uint8_t>;

int nearest_factor(int value) {
    const int quotient = value / kFactor;
    const int remainder = value % kFactor;
    return kFactor * (quotient +
                      (remainder > kFactor / 2 || (remainder == kFactor / 2 && quotient % 2 != 0)));
}

double cubic(double distance) {
    const double x = std::abs(distance);
    if (x < 1.0)
        return ((1.5 * x - 2.5) * x) * x + 1.0;
    if (x < 2.0)
        return ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0;
    return 0;
}

struct Sample {
    int first;
    std::vector<int32_t> weights;
};

std::vector<Sample> bicubic_weights(int input, int output) {
    const double spacing = static_cast<double>(input) / output;
    const double support = std::max(spacing, 1.0);
    std::vector<Sample> samples;
    samples.reserve(output);
    for (int i = 0; i < output; ++i) {
        const double center = (i + 0.5) * spacing;
        const int first = std::max(0, static_cast<int>(center - 2.0 * support + 0.5));
        const int last = std::min(input, static_cast<int>(center + 2.0 * support + 0.5));
        std::vector<double> coefficients;
        double total = 0.0;
        for (int index = first; index < last; ++index) {
            const double coefficient = cubic((index + 0.5 - center) / support);
            coefficients.push_back(coefficient);
            total += coefficient;
        }
        if (!(total > 0.0))
            throw std::runtime_error("Empty ERNIE VL bicubic filter");
        auto& sample = samples.emplace_back(Sample{first, {}});
        for (const double coefficient : coefficients)
            sample.weights.push_back(
                static_cast<int32_t>(std::lround(coefficient / total * kScale)));
    }
    return samples;
}

Pixels resize_axis(const Pixels& image, ImageSize source, ImageSize destination, bool horizontal) {
    const auto taps = horizontal ? bicubic_weights(source.width, destination.width)
                                 : bicubic_weights(source.height, destination.height);
    Pixels result(static_cast<std::size_t>(destination.height) * destination.width * 3);
    const int stride = horizontal ? 3 : source.width * 3;
    for (int y = 0; y < destination.height; ++y) {
        for (int x = 0; x < destination.width; ++x) {
            const auto& tap = taps[horizontal ? x : y];
            const int input_y = horizontal ? y : tap.first;
            const int input_x = horizontal ? tap.first : x;
            const std::size_t first =
                (static_cast<std::size_t>(input_y) * source.width + input_x) * 3;
            const std::size_t target = (static_cast<std::size_t>(y) * destination.width + x) * 3;
            for (std::size_t c = 0; c < 3; ++c) {
                int64_t total = kScale / 2;
                for (std::size_t i = 0; i < tap.weights.size(); ++i)
                    total += int64_t{image[first + i * stride + c]} * tap.weights[i];
                result[target + c] =
                    static_cast<uint8_t>(std::clamp(total >> kPrecision, int64_t{0}, int64_t{255}));
            }
        }
    }
    return result;
}

Pixels read_rgb(const internal::ImageView& image) {
    if (!image.data || image.height == 0 || image.height > 8192 || image.width == 0 ||
        image.width > 8192 || (image.channels != 1 && image.channels != 3 && image.channels != 4))
        throw std::invalid_argument("Invalid ERNIE VL image dimensions or channel count");
    const std::size_t area = static_cast<std::size_t>(image.height) * image.width;
    if (area > 32U * 1024 * 1024)
        throw std::invalid_argument("ERNIE VL source image exceeds the pixel limit");
    const bool is_float = image.format == internal::ImageFormat::Float32;
    if ((!is_float && image.format != internal::ImageFormat::UInt8) ||
        image.byte_size != area * image.channels * (is_float ? sizeof(float) : 1))
        throw std::invalid_argument("Invalid ERNIE VL image format or byte size");

    Pixels rgb(3 * area);
    const auto* data = static_cast<const uint8_t*>(image.data);
    for (std::size_t px = 0; px < area; ++px) {
        for (std::size_t c = 0; c < 3; ++c) {
            const std::size_t src = px * image.channels + (image.channels == 1 ? 0 : c);
            if (is_float) {
                float value;
                std::memcpy(&value, data + src * sizeof(float), sizeof(float));
                if (!std::isfinite(value) || value < 0.0F || value > 1.0F)
                    throw std::invalid_argument("Invalid ERNIE VL float pixel");
                rgb[3 * px + c] = static_cast<uint8_t>(std::lround(value * 255.0F));
            } else {
                rgb[3 * px + c] = data[src];
            }
        }
    }
    return rgb;
}

uint16_t to_bf16(float value) {
    static_assert(sizeof(float) == sizeof(uint32_t));
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    return static_cast<uint16_t>((bits + 0x7FFFU + ((bits >> 16) & 1U)) >> 16);
}

} // namespace

ImageSize resize_shape(ImageSize original, bool video, int max_patches) {
    if (original.height < 1 || original.height > 8192 || original.width < 1 ||
        original.width > 8192 || max_patches < 16 || max_patches > 4096)
        throw std::invalid_argument("Invalid ERNIE VL resize profile");
    const int min_pixels = (video ? 299 : 4) * kFactor * kFactor;
    const int max_pixels = max_patches * kPatch * kPatch;
    if (max_pixels < min_pixels)
        throw std::invalid_argument("ERNIE VL resize profile cannot fit the minimum pixels");
    auto [height, width] = original;
    if (height > 200 * width) {
        width = std::max(kFactor, nearest_factor(width));
        height = 200 * width;
    } else if (width > 200 * height) {
        height = std::max(kFactor, nearest_factor(height));
        width = 200 * height;
    }
    int out_h = std::max(kFactor, nearest_factor(height));
    int out_w = std::max(kFactor, nearest_factor(width));
    const auto area = static_cast<double>(height) * width;
    if (out_h * out_w > max_pixels) {
        const double scale = std::sqrt(max_pixels / area);
        out_h = kFactor * static_cast<int>(std::floor(height * scale / kFactor));
        out_w = kFactor * static_cast<int>(std::floor(width * scale / kFactor));
    } else if (out_h * out_w < min_pixels) {
        const double scale = std::sqrt(min_pixels / area);
        out_h = kFactor * static_cast<int>(std::ceil(height * scale / kFactor));
        out_w = kFactor * static_cast<int>(std::ceil(width * scale / kFactor));
    }
    if (out_h * out_w < min_pixels || out_h * out_w > max_pixels)
        throw std::invalid_argument("ERNIE VL resize exceeds the pixel budget");
    return {out_h, out_w};
}

FramePatches frame_patches(const internal::ImageView& view, ImageSize output) {
    const auto area = int64_t{output.height} * output.width;
    if (output.height < kFactor || output.width < kFactor || output.height % kFactor != 0 ||
        output.width % kFactor != 0 || area > 4096 * kPatch * kPatch)
        throw std::invalid_argument("Invalid ERNIE VL output grid");
    auto rgb = read_rgb(view);
    ImageSize source{static_cast<int>(view.height), static_cast<int>(view.width)};
    if (source.width != output.width) {
        const ImageSize destination{source.height, output.width};
        rgb = resize_axis(rgb, source, destination, true);
        source = destination;
    }
    if (source.height != output.height)
        rgb = resize_axis(rgb, source, output, false);

    constexpr std::array means{0.48145466F, 0.4578275F, 0.40821073F};
    constexpr std::array deviations{0.26862954F, 0.26130258F, 0.27577711F};
    FramePatches result{output.height / kPatch, output.width / kPatch, {}, {}};
    result.values.reserve(static_cast<std::size_t>(area) * 3);
    result.phases.reserve(static_cast<std::size_t>(result.rows) * result.columns * 80);
    std::array<float, 20> inv_frequency{};
    for (std::size_t i = 0; i < inv_frequency.size(); ++i)
        inv_frequency[i] = 1.0F / std::pow(10000.0F, static_cast<float>(i) / 20.0F);
    for (int row = 0; row < result.rows; row += 2)
        for (int col = 0; col < result.columns; col += 2)
            for (int dy = 0; dy < 2; ++dy)
                for (int dx = 0; dx < 2; ++dx) {
                    const int y = row + dy, x = col + dx;
                    for (int channel = 0; channel < 3; ++channel)
                        for (int py = 0; py < kPatch; ++py)
                            for (int px = 0; px < kPatch; ++px) {
                                const auto index =
                                    (static_cast<std::size_t>(y * kPatch + py) * output.width +
                                     x * kPatch + px) *
                                        3 +
                                    channel;
                                const float unit = static_cast<float>(rgb[index]) / 255.0F;
                                result.values.push_back(
                                    to_bf16((unit - means[channel]) / deviations[channel]));
                            }
                    for (int axis : {y, x, y, x})
                        for (const float frequency : inv_frequency)
                            result.phases.push_back(static_cast<float>(axis) * frequency);
                }
    return result;
}

} // namespace trtmc::ernie4_5_vl_moe
