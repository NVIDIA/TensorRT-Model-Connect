/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "trtmc/internal/image.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace trtmc::lightglue {
inline constexpr int kHeight = 480;
inline constexpr int kWidth = 640;
inline constexpr int kMaxSourceSide = 4096;

struct Filter {
    int start;
    std::vector<float> weights;
};

inline std::vector<Filter> bilinear_filters(int length, int output_length) {
    const double step = static_cast<double>(length) / output_length;
    const double support = std::max(step, 1.0);
    std::vector<Filter> filters;
    filters.reserve(output_length);
    for (int target = 0; target < output_length; ++target) {
        const double center = (target + 0.5) * step - 0.5;
        const int start = std::max(0, static_cast<int>(std::floor(center - support + 1)));
        const int end = std::min(length, static_cast<int>(std::ceil(center + support)));
        double total = 0;
        auto& filter = filters.emplace_back(Filter{start, {}});
        for (int index = start; index < end; ++index) {
            const double weight = std::max(0.0, 1 - std::abs(index - center) / support);
            filter.weights.push_back(static_cast<float>(weight));
            total += weight;
        }
        for (auto& weight : filter.weights)
            weight = static_cast<float>(weight / total);
    }
    return filters;
}

inline float round_byte(float value) {
    const auto base = std::floor(value);
    const auto remainder = value - base;
    if (remainder > 0.5F || (remainder == 0.5F && std::fmod(base, 2.0F) != 0))
        return base + 1.0F;
    return base;
}

inline std::vector<float> grayscale(const internal::ImageView& image) {
    using internal::ImageFormat;
    if (!image.data || image.channels != 3 || !image.width || !image.height ||
        image.width > kMaxSourceSide || image.height > kMaxSourceSide)
        throw std::invalid_argument(
            "LightGlue requires nonempty RGB images up to 4096 pixels per side");
    const bool is_byte = image.format == ImageFormat::UInt8;
    const auto count = static_cast<std::size_t>(image.height) * image.width * 3;
    const auto expected_size = count * (is_byte ? 1 : sizeof(float));
    if ((!is_byte && image.format != ImageFormat::Float32) || image.byte_size != expected_size)
        throw std::invalid_argument("Invalid LightGlue RGB storage");
    const auto* bytes = static_cast<const unsigned char*>(image.data);
    const auto pixel = [bytes, is_byte](std::size_t index) {
        if (is_byte)
            return static_cast<float>(bytes[index]);
        float value;
        std::memcpy(&value, bytes + index * sizeof(float), sizeof(value));
        if (!std::isfinite(value) || value < 0 || value > 1)
            throw std::invalid_argument("LightGlue floating-point RGB pixels must be in [0, 1]");
        return value;
    };

    const auto horizontal = bilinear_filters(static_cast<int>(image.width), kWidth);
    const auto vertical = bilinear_filters(static_cast<int>(image.height), kHeight);
    std::vector<float> rows(static_cast<std::size_t>(image.height) * kWidth * 3);
    for (std::size_t y = 0; y < image.height; ++y) {
        for (int x = 0; x < kWidth; ++x) {
            const auto& filter = horizontal[x];
            for (std::size_t i = 0; i < filter.weights.size(); ++i) {
                const auto source = (y * image.width + filter.start + i) * 3;
                for (std::size_t channel = 0; channel < 3; ++channel)
                    rows[(y * kWidth + x) * 3 + channel] +=
                        pixel(source + channel) * filter.weights[i];
            }
        }
    }

    std::vector<float> result(kHeight * kWidth);
    for (int y = 0; y < kHeight; ++y) {
        const auto& filter = vertical[y];
        for (int x = 0; x < kWidth; ++x) {
            float rgb[3]{};
            for (std::size_t i = 0; i < filter.weights.size(); ++i) {
                const auto source = ((filter.start + i) * kWidth + x) * 3;
                for (std::size_t channel = 0; channel < 3; ++channel)
                    rgb[channel] += rows[source + channel] * filter.weights[i];
            }
            if (is_byte) {
                for (auto& channel : rgb)
                    channel = round_byte(channel) * (1.0F / 255.0F);
            }
            result[y * kWidth + x] = rgb[0] == rgb[1] && rgb[0] == rgb[2]
                                         ? rgb[0]
                                         : 0.2989F * rgb[0] + 0.587F * rgb[1] + 0.114F * rgb[2];
        }
    }
    return result;
}
} // namespace trtmc::lightglue
