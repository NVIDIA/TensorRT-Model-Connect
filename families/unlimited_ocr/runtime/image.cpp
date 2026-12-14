/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/unlimited_ocr/runtime/image.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace trtmc::unlimited_ocr {
namespace {

struct Filter {
    std::int32_t start;
    std::vector<std::int32_t> coefficients;
};

double cubic(double value) {
    value = std::abs(value);
    if (value < 1)
        return ((1.5 * value - 2.5) * value) * value + 1;
    return value < 2 ? ((-0.5 * value + 2.5) * value - 4) * value + 2 : 0;
}

std::vector<Filter> filters(std::int32_t source, std::int32_t target) {
    const double scale = static_cast<double>(source) / target;
    const double stretch = std::max(1.0, scale);
    std::vector<Filter> result;
    for (std::int32_t output = 0; output < target; ++output) {
        const double center = (output + 0.5) * scale;
        const auto start = std::max(0, static_cast<std::int32_t>(center - 2 * stretch + 0.5));
        const auto end = std::min(source, static_cast<std::int32_t>(center + 2 * stretch + 0.5));
        std::vector<double> weights;
        double sum = 0;
        for (auto input = start; input < end; ++input) {
            const double weight = cubic((input - center + 0.5) / stretch);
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
                                 std::int32_t output_height) {
    const auto horizontal = filters(width, output_width);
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
    const auto vertical = filters(height, output_height);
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
        image.height > INT32_MAX || image.width > INT32_MAX ||
        (image.format != internal::ImageFormat::UInt8 &&
         image.format != internal::ImageFormat::Float32))
        throw std::invalid_argument("Unlimited-OCR requires one nonempty host RGB image");
    const std::uint64_t count = static_cast<std::uint64_t>(image.height) * image.width * 3;
    const std::size_t item_size = image.format == internal::ImageFormat::UInt8 ? 1 : sizeof(float);
    if (count > std::numeric_limits<std::size_t>::max() / item_size ||
        image.byte_size != count * item_size)
        throw std::invalid_argument("Unlimited-OCR RGB storage does not match its dimensions");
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
                    "Unlimited-OCR float RGB pixels must be finite in [0,1]");
            result[i] = static_cast<std::uint8_t>(std::lround(value * 255.0F));
        }
    }
    return result;
}

} // namespace

TileGrid tile_grid(const internal::ImageView& image) {
    constexpr int32_t tile = 640;
    if (!image.width || !image.height || image.width > INT32_MAX || image.height > INT32_MAX)
        throw std::invalid_argument("Unlimited-OCR requires nonempty image dimensions");
    if (std::max(image.width, image.height) <= tile)
        return {};
    const double aspect = static_cast<double>(image.width) / image.height;
    const double area = static_cast<double>(image.width) * image.height;
    double best = std::numeric_limits<double>::infinity();
    TileGrid grid;
    // Visit checkpoint candidate grids in ascending tile count, then width.
    for (int32_t count = 2; count <= 32; ++count) {
        for (int32_t columns = 1; columns <= count; ++columns) {
            if (count % columns != 0)
                continue;
            const auto rows = count / columns;
            const double delta = std::abs(aspect - static_cast<double>(columns) / rows);
            if (delta < best || (delta == best && area > 0.5 * tile * tile * count)) {
                best = delta;
                grid = {columns, rows};
            }
        }
    }
    return grid;
}

ImageViews prepare_views(const internal::ImageView& image, TileGrid grid) {
    constexpr int32_t global = 1024;
    constexpr int32_t tile = 640;
    auto source = image_bytes(image);
    const auto width = static_cast<std::int32_t>(image.width);
    const auto height = static_cast<std::int32_t>(image.height);
    const double scale = static_cast<double>(global) / std::max(width, height);
    const int32_t global_width = static_cast<int32_t>(std::nearbyint(width * scale));
    const int32_t global_height = static_cast<int32_t>(std::nearbyint(height * scale));
    if (global_width <= 0 || global_height <= 0)
        throw std::invalid_argument("Unlimited-OCR image aspect ratio is too extreme");
    const auto global_rgb = resize(source, width, height, global_width, global_height);

    auto fill = [](const std::vector<std::uint8_t>& rgb, int32_t width, auto x, auto y,
                   int32_t size, int32_t crop_width, int32_t crop_height, int32_t left,
                   int32_t top) {
        std::vector<float> plane(static_cast<std::size_t>(3) * size * size,
                                 (127.0F / 255.0F - 0.5F) / 0.5F);
        for (int32_t channel = 0; channel < 3; ++channel)
            for (int32_t row = 0; row < crop_height; ++row)
                for (int32_t col = 0; col < crop_width; ++col) {
                    const auto pixel =
                        rgb[(static_cast<std::size_t>(row + y) * width + col + x) * 3 + channel];
                    plane[(static_cast<std::size_t>(channel) * size + row + top) * size + col +
                          left] = (pixel / 255.0F - 0.5F) / 0.5F;
                }
        return plane;
    };
    ImageViews result;
    result.global = fill(global_rgb, global_width, 0, 0, global, global_width, global_height,
                         (global - global_width) / 2, (global - global_height) / 2);

    if (grid.rows == 0)
        return result;
    result.columns = grid.columns;
    result.rows = grid.rows;
    const auto canvas_width = result.columns * tile;
    const auto canvas = resize(source, width, height, canvas_width, result.rows * tile);
    for (int32_t row = 0; row < result.rows; ++row)
        for (int32_t col = 0; col < result.columns; ++col)
            result.local.push_back(
                fill(canvas, canvas_width, col * tile, row * tile, tile, tile, tile, 0, 0));
    return result;
}

} // namespace trtmc::unlimited_ocr
