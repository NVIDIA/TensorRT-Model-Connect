/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/joyimage/runtime/source_image.h"

#include "families/joyimage/runtime/sampling.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace trtmc::joyimage {
namespace {

struct Filter {
    std::size_t start;
    std::vector<std::int32_t> weights;
};

constexpr auto kWeightScale = 1 << 22;

// Antialiased bilinear, quantized per pass as for an RGB Pillow image.
std::vector<Filter> filters(std::size_t input, std::int64_t resized, int output) {
    const auto crop = (resized - output) / 2;
    const auto inverse = static_cast<double>(input) / static_cast<double>(resized);
    const auto radius = std::max(1.0, inverse);
    std::vector<Filter> result;
    result.reserve(static_cast<std::size_t>(output));
    for (int i = 0; i < output; ++i) {
        const auto center = (static_cast<double>(crop + i) + 0.5) * inverse;
        const auto lo = static_cast<std::size_t>(std::max(0.0, center - radius + 0.5));
        const auto hi = std::min(input, static_cast<std::size_t>(center + radius + 0.5));
        std::vector<double> weights;
        weights.reserve(hi - lo);
        double total = 0.0;
        for (auto j = lo; j < hi; ++j) {
            const auto distance = std::abs((static_cast<double>(j) + 0.5 - center) / radius);
            const auto weight = std::max(0.0, 1.0 - distance);
            weights.push_back(weight);
            total += weight;
        }
        Filter filter{lo, {}};
        filter.weights.reserve(weights.size());
        for (const auto weight : weights)
            filter.weights.push_back(
                static_cast<std::int32_t>(std::lround(weight * kWeightScale / total)));
        result.push_back(std::move(filter));
    }
    return result;
}

std::uint8_t finish(std::int64_t sum) {
    return static_cast<std::uint8_t>(
        std::clamp((sum + kWeightScale / 2) / kWeightScale, std::int64_t{0}, std::int64_t{255}));
}

std::vector<std::uint8_t> rgb(const internal::ImageView& input) {
    const auto h = static_cast<std::size_t>(input.height);
    const auto w = static_cast<std::size_t>(input.width);
    if (!input.data || h == 0 || w == 0 || input.channels != 3)
        throw std::invalid_argument("JoyImage requires one nonempty RGB image");
    const bool floating = input.format == internal::ImageFormat::Float32;
    if (!floating && input.format != internal::ImageFormat::UInt8)
        throw std::invalid_argument("JoyImage accepts UInt8 or Float32 RGB input");
    const auto pixel_bytes = 3 * (floating ? sizeof(float) : 1);
    if (h > std::numeric_limits<std::size_t>::max() / pixel_bytes / w ||
        input.byte_size != h * w * pixel_bytes)
        throw std::invalid_argument("JoyImage source size does not match its shape");
    const auto* bytes = static_cast<const std::uint8_t*>(input.data);
    if (!floating)
        return {bytes, bytes + input.byte_size};
    std::vector<std::uint8_t> values(h * w * 3);
    for (std::size_t i = 0; i < values.size(); ++i) {
        float value;
        std::memcpy(&value, bytes + i * sizeof(float), sizeof(float));
        if (!std::isfinite(value) || value < 0.0F || value > 1.0F)
            throw std::invalid_argument("JoyImage Float32 source values must be finite in [0, 1]");
        values[i] = static_cast<std::uint8_t>(std::lround(value * 255.0F));
    }
    return values;
}

} // namespace

SourceImages prepare_image(const internal::ImageView& source, int height, int width) {
    if (height <= 0 || width <= 0)
        throw std::invalid_argument("JoyImage target dimensions must be positive");
    const auto input = rgb(source);
    const auto scale = std::max(static_cast<double>(height) / source.height,
                                static_cast<double>(width) / source.width);
    const auto resize_h = static_cast<std::int64_t>(std::ceil(source.height * scale));
    const auto resize_w = static_cast<std::int64_t>(std::ceil(source.width * scale));
    const auto vertical = filters(source.height, resize_h, height);
    const auto horizontal = filters(source.width, resize_w, width);
    // Pillow 13.0 rounds RGB to bytes after each pass and changes pass order
    // for tall downscales, so preserving the order matters for exact pixels.
    const auto shrink_h = static_cast<std::int64_t>(source.height) - resize_h;
    const auto shrink_w = static_cast<std::int64_t>(source.width) - resize_w;
    const bool vertical_first = shrink_h > 0 && shrink_h > 2 * shrink_w;
    const auto& row_filters = vertical_first ? horizontal : vertical;
    const auto& column_filters = vertical_first ? vertical : horizontal;
    const auto first_row = row_filters.front().start;
    const auto last_row = row_filters.back().start + row_filters.back().weights.size();
    const auto columns = column_filters.size();
    const auto target_width = static_cast<std::size_t>(width);
    if (last_row - first_row > std::numeric_limits<std::size_t>::max() / columns / 3)
        throw std::invalid_argument("JoyImage intermediate image size overflows");
    std::vector<std::uint8_t> resized_rows((last_row - first_row) * columns * 3);
    for (auto row = first_row; row < last_row; ++row) {
        for (std::size_t col = 0; col < columns; ++col) {
            const auto& filter = column_filters[col];
            for (std::size_t channel = 0; channel < 3; ++channel) {
                std::int64_t sum = 0;
                for (std::size_t i = 0; i < filter.weights.size(); ++i) {
                    const auto sample = filter.start + i;
                    const auto pixel =
                        vertical_first ? sample * source.width + row : row * source.width + sample;
                    const auto offset = pixel * 3 + channel;
                    sum += filter.weights[i] * static_cast<std::int64_t>(input[offset]);
                }
                resized_rows[((row - first_row) * columns + col) * 3 + channel] = finish(sum);
            }
        }
    }
    const auto spatial = static_cast<std::size_t>(height) * target_width;
    SourceImages result{std::vector<float>(3 * spatial), std::vector<float>(3 * spatial)};
    for (std::size_t row = 0; row < row_filters.size(); ++row) {
        const auto& filter = row_filters[row];
        for (std::size_t col = 0; col < columns; ++col) {
            for (std::size_t channel = 0; channel < 3; ++channel) {
                std::int64_t sum = 0;
                for (std::size_t i = 0; i < filter.weights.size(); ++i) {
                    const auto j = ((filter.start + i - first_row) * columns + col) * 3 + channel;
                    sum += filter.weights[i] * static_cast<std::int64_t>(resized_rows[j]);
                }
                const auto value = static_cast<float>(finish(sum));
                const auto pixel =
                    vertical_first ? col * target_width + row : row * target_width + col;
                const auto offset = channel * spatial + pixel;
                result.conditioner_chw[offset] = (value * (1.0F / 255.0F) - 0.5F) / 0.5F;
                result.vae_chw[offset] = bf16(bf16(value / 127.5F) - 1.0F);
            }
        }
    }
    return result;
}

} // namespace trtmc::joyimage
