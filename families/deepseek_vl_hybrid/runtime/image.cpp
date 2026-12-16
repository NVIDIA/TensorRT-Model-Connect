/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/deepseek_vl_hybrid/runtime/image.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace trtmc::deepseek_vl_hybrid {
namespace {

struct Filter {
    std::int32_t start;
    std::vector<std::int32_t> coefficients;
};

double cubic(double value, bool bicubic) {
    value = std::abs(value);
    if (!bicubic)
        return std::max(0.0, 1.0 - value);
    if (value < 1)
        return ((1.5 * value - 2.5) * value) * value + 1;
    return value < 2 ? ((-0.5 * value + 2.5) * value - 4) * value + 2 : 0;
}

std::vector<Filter> filters(std::int32_t source, std::int32_t target, bool bicubic) {
    const double scale = static_cast<double>(source) / target;
    const double stretch = std::max(1.0, scale);
    const double support = (bicubic ? 2 : 1) * stretch;
    std::vector<Filter> result;
    for (std::int32_t output = 0; output < target; ++output) {
        const double center = (output + 0.5) * scale;
        const auto start = std::max(0, static_cast<std::int32_t>(center - support + 0.5));
        const auto end = std::min(source, static_cast<std::int32_t>(center + support + 0.5));
        std::vector<double> weights;
        double sum = 0;
        for (auto input = start; input < end; ++input) {
            const double weight = cubic((input - center + 0.5) / stretch, bicubic);
            weights.push_back(weight);
            sum += weight;
        }
        Filter filter{start, {}};
        for (const double weight : weights)
            filter.coefficients.push_back(
                static_cast<std::int32_t>(std::lround(weight / sum * (1 << 22))));
        result.push_back(std::move(filter));
    }
    return result;
}

// Pillow RGB bicubic uses separable antialiasing with fixed 22-bit weights,
// half-pixel centers, and byte rounding/clamping after each axis.
std::vector<std::uint8_t> resize(const std::vector<std::uint8_t>& source, std::int32_t width,
                                 std::int32_t height, std::int32_t output_width,
                                 std::int32_t output_height, bool bicubic) {
    const auto horizontal = filters(width, output_width, bicubic);
    std::vector<std::uint8_t> intermediate(static_cast<std::size_t>(height) * output_width * 3);
    for (std::int32_t y = 0; y < height; ++y)
        for (std::int32_t x = 0; x < output_width; ++x)
            for (std::int32_t channel = 0; channel < 3; ++channel) {
                const auto& filter = horizontal[x];
                std::int64_t value = 1 << 21;
                for (std::size_t i = 0; i < filter.coefficients.size(); ++i)
                    value += static_cast<std::int64_t>(filter.coefficients[i]) *
                             source[(static_cast<std::size_t>(y) * width + filter.start + i) * 3 +
                                    channel];
                intermediate[(static_cast<std::size_t>(y) * output_width + x) * 3 + channel] =
                    static_cast<std::uint8_t>(std::clamp<std::int64_t>(value >> 22, 0, 255));
            }
    const auto vertical = filters(height, output_height, bicubic);
    std::vector<std::uint8_t> output(static_cast<std::size_t>(output_height) * output_width * 3);
    for (std::int32_t y = 0; y < output_height; ++y)
        for (std::int32_t x = 0; x < output_width; ++x)
            for (std::int32_t channel = 0; channel < 3; ++channel) {
                const auto& filter = vertical[y];
                std::int64_t value = 1 << 21;
                for (std::size_t i = 0; i < filter.coefficients.size(); ++i)
                    value +=
                        static_cast<std::int64_t>(filter.coefficients[i]) *
                        intermediate[((static_cast<std::size_t>(filter.start) + i) * output_width +
                                      x) *
                                         3 +
                                     channel];
                output[(static_cast<std::size_t>(y) * output_width + x) * 3 + channel] =
                    static_cast<std::uint8_t>(std::clamp<std::int64_t>(value >> 22, 0, 255));
            }
    return output;
}

std::vector<std::uint8_t> image_bytes(const internal::ImageView& image) {
    if (!image.data || !image.height || !image.width || image.channels != 3 ||
        image.height > 8192 || image.width > 8192 ||
        (image.format != internal::ImageFormat::UInt8 &&
         image.format != internal::ImageFormat::Float32))
        throw std::invalid_argument("DeepSeek-VL Hybrid requires one nonempty host RGB image");
    const std::uint64_t count = static_cast<std::uint64_t>(image.height) * image.width * 3;
    if (count > 3ULL * 4096 * 4096)
        throw std::invalid_argument(
            "DeepSeek-VL Hybrid RGB image exceeds the 16-megapixel work limit");
    const std::size_t item_size = image.format == internal::ImageFormat::UInt8 ? 1 : sizeof(float);
    if (count > std::numeric_limits<std::size_t>::max() / item_size ||
        image.byte_size != count * item_size)
        throw std::invalid_argument("DeepSeek-VL Hybrid RGB storage does not match its dimensions");
    std::vector<std::uint8_t> result(static_cast<std::size_t>(count));
    if (image.format == internal::ImageFormat::UInt8) {
        std::memcpy(result.data(), image.data, result.size());
    } else {
        const auto* bytes = static_cast<const unsigned char*>(image.data);
        for (std::size_t i = 0; i < result.size(); ++i) {
            float value;
            std::memcpy(&value, bytes + i * sizeof(float), sizeof(float));
            if (!std::isfinite(value) || value < 0 || value > 1)
                throw std::invalid_argument(
                    "DeepSeek-VL Hybrid float RGB pixels must be finite in [0,1]");
            result[i] = static_cast<std::uint8_t>(std::lround(value * 255.0F));
        }
    }
    return result;
}

} // namespace

namespace {

std::int32_t rounded_ratio(std::int32_t value, std::int32_t scale, std::int32_t denominator) {
    const auto numerator = value * scale;
    const auto quotient = numerator / denominator;
    const auto twice_remainder = 2 * (numerator % denominator);
    return quotient +
           (twice_remainder > denominator || (twice_remainder == denominator && quotient % 2 != 0));
}

std::vector<std::uint8_t> padded_high(const std::vector<std::uint8_t>& source, std::int32_t width,
                                      std::int32_t height) {
    const auto longest = std::max(width, height);
    const auto scaled_width = std::max(14, rounded_ratio(width, kHighSize, longest));
    const auto scaled_height = std::max(14, rounded_ratio(height, kHighSize, longest));
    const auto content = resize(source, width, height, scaled_width, scaled_height, true);
    constexpr std::array<std::uint8_t, 3> background{127, 127, 127};
    std::vector<std::uint8_t> padded(3 * kHighSize * kHighSize);
    for (std::size_t pixel = 0; pixel < padded.size(); pixel += 3)
        std::copy(background.begin(), background.end(), padded.data() + pixel);
    const auto left = (kHighSize - scaled_width) / 2;
    const auto top = (kHighSize - scaled_height) / 2;
    for (std::int32_t row = 0; row < scaled_height; ++row)
        std::copy_n(content.data() + row * scaled_width * 3, scaled_width * 3,
                    padded.data() + ((top + row) * kHighSize + left) * 3);
    return padded;
}

std::vector<float> normalize(const std::vector<std::uint8_t>& bytes,
                             const std::array<float, 3>& mean,
                             const std::array<float, 3>& deviation) {
    const auto area = bytes.size() / 3;
    std::vector<float> pixels(bytes.size());
    for (std::size_t channel = 0; channel < 3; ++channel) {
        for (std::size_t pixel = 0; pixel < area; ++pixel) {
            const float scaled = static_cast<float>(bytes[pixel * 3 + channel] * (1.0 / 255.0));
            pixels[channel * area + pixel] = (scaled - mean[channel]) / deviation[channel];
        }
    }
    return pixels;
}

} // namespace

ModelPixels preprocess(const internal::ImageView& image) {
    const auto source = image_bytes(image);
    const auto high = padded_high(source, static_cast<std::int32_t>(image.width),
                                  static_cast<std::int32_t>(image.height));
    const auto low = resize(high, kHighSize, kHighSize, kLowSize, kLowSize, false);
    return {normalize(low, {0.5F, 0.5F, 0.5F}, {0.5F, 0.5F, 0.5F}),
            normalize(high, {0.48145466F, 0.4578275F, 0.40821073F},
                      {0.26862954F, 0.26130258F, 0.27577711F})};
}

} // namespace trtmc::deepseek_vl_hybrid
