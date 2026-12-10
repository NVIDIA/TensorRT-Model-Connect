/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/glpn/runtime/preprocess.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace trtmc::glpn {
namespace {

constexpr int kChannels = 3;
constexpr int kFractionBits = 22;
constexpr int kOne = 1 << kFractionBits;

struct Filter {
    int first{};
    std::vector<int> weights;
};

std::vector<Filter> bilinear_filters(int source, int target) {
    const double scale = static_cast<double>(source) / target;
    std::vector<Filter> result(target);
    for (int out = 0; out < target; ++out) {
        const double center = (out + 0.5) * scale;
        const int first = std::max(0, static_cast<int>(center - scale + 0.5));
        const int last = std::min(source, static_cast<int>(center + scale + 0.5));
        std::vector<double> weights;
        double sum = 0;
        for (int i = first; i < last; ++i) {
            const double weight = std::max(0.0, 1.0 - std::abs((i + 0.5 - center) / scale));
            weights.push_back(weight);
            sum += weight;
        }
        auto& filter = result[out];
        filter.first = first;
        for (const double weight : weights)
            filter.weights.push_back(static_cast<int>(std::round(weight / sum * kOne)));
    }
    return result;
}

template <class Read>
std::uint8_t filtered_pixel(const Filter& filter, Read read) {
    // Pillow rounds each separable pass to a byte for RGB inputs.
    int accumulator = kOne / 2;
    for (std::size_t tap = 0; tap < filter.weights.size(); ++tap)
        accumulator += read(filter.first + tap) * filter.weights[tap];
    return static_cast<std::uint8_t>(std::min(255, accumulator >> kFractionBits));
}

bool valid_target(std::uint32_t size) {
    return size >= 32 && size <= 1024 && size % 32 == 0;
}

} // namespace

std::vector<float> preprocess(const internal::ImageView& image, std::uint32_t height,
                              std::uint32_t width) {
    const bool is_float = image.format == internal::ImageFormat::Float32;
    if (!valid_target(height) || !valid_target(width) || image.height / 32 * 32 != height ||
        image.width / 32 * 32 != width || image.channels != kChannels || !image.data ||
        (!is_float && image.format != internal::ImageFormat::UInt8))
        throw std::invalid_argument(
            "GLPN expects RGB input with geometry matching the engine after rounding down");
    const auto elements = image.height * image.width * kChannels;
    if (image.byte_size != elements * (is_float ? sizeof(float) : sizeof(std::uint8_t)))
        throw std::invalid_argument("GLPN input byte size does not match its geometry");

    const auto* bytes = static_cast<const std::uint8_t*>(image.data);
    const auto* floats = static_cast<const float*>(image.data);
    if (is_float && !std::all_of(floats, floats + elements, [](float value) {
            return std::isfinite(value) && value >= 0.0F && value <= 1.0F;
        }))
        throw std::invalid_argument("GLPN float RGB inputs must be finite and in [0, 1]");

    const auto area = height * width;
    std::vector<float> output(area * kChannels);
    if (height == image.height && width == image.width) {
        for (std::uint32_t i = 0; i < area; ++i) {
            for (int c = 0; c < kChannels; ++c) {
                const auto index = i * kChannels + c;
                output[c * area + i] = is_float ? floats[index] : bytes[index] / 255.0F;
            }
        }
        return output;
    }

    const auto horizontal = bilinear_filters(image.width, width);
    const auto vertical = bilinear_filters(image.height, height);
    std::vector<std::uint8_t> intermediate(image.height * width * kChannels);
    for (std::uint32_t y = 0; y < image.height; ++y) {
        for (std::uint32_t x = 0; x < width; ++x) {
            for (int c = 0; c < kChannels; ++c) {
                intermediate[(y * width + x) * kChannels + c] =
                    filtered_pixel(horizontal[x], [&](std::size_t column) {
                        const auto index = (y * image.width + column) * kChannels + c;
                        return is_float
                                   ? static_cast<std::uint8_t>(std::lround(floats[index] * 255.0F))
                                   : bytes[index];
                    });
            }
        }
    }
    for (std::uint32_t y = 0; y < height; ++y) {
        for (std::uint32_t x = 0; x < width; ++x) {
            for (int c = 0; c < kChannels; ++c) {
                const auto pixel = filtered_pixel(vertical[y], [&](std::size_t row) {
                    return intermediate[(row * width + x) * kChannels + c];
                });
                output[c * area + y * width + x] = pixel / 255.0F;
            }
        }
    }
    return output;
}

} // namespace trtmc::glpn
