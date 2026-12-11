/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/mllama/runtime/image_preprocess.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <utility>

namespace trtmc::mllama {
namespace {

constexpr std::int32_t kPrecisionBits = 22;
constexpr std::int64_t kScale = std::int64_t{1} << kPrecisionBits;
constexpr std::int64_t kRounding = std::int64_t{1} << (kPrecisionBits - 1);

struct Span {
    std::int32_t first{0};
    std::vector<std::int32_t> weights;
};

double triangle(double value) {
    value = std::abs(value);
    return value < 1.0 ? 1.0 - value : 0.0;
}

std::vector<Span> plan(std::int32_t input_size, std::int32_t output_size) {
    const double scale = static_cast<double>(input_size) / output_size;
    const double filter_scale = std::max(scale, 1.0);
    const double support = 1.0 * filter_scale;
    const double inverse_filter_scale = 1.0 / filter_scale;
    std::vector<Span> spans(static_cast<std::size_t>(output_size));
    for (std::int32_t index = 0; index < output_size; ++index) {
        const double center = (static_cast<double>(index) + 0.5) * scale;
        const auto first =
            std::max<std::int32_t>(0, static_cast<std::int32_t>(center - support + 0.5));
        const auto end =
            std::min<std::int32_t>(input_size, static_cast<std::int32_t>(center + support + 0.5));
        if (end <= first)
            throw std::runtime_error("Mllama resize produced an empty filter support");
        std::vector<double> floating(static_cast<std::size_t>(end - first));
        double total = 0.0;
        for (std::int32_t source = first; source < end; ++source) {
            const double weight =
                triangle((static_cast<double>(source) - center + 0.5) * inverse_filter_scale);
            floating[static_cast<std::size_t>(source - first)] = weight;
            total += weight;
        }
        if (!std::isfinite(total) || total == 0.0)
            throw std::runtime_error("Mllama resize has invalid filter coefficients");
        auto& span = spans[static_cast<std::size_t>(index)];
        span.first = first;
        for (const double weight : floating) {
            const double scaled = weight / total * static_cast<double>(kScale);
            span.weights.push_back(
                static_cast<std::int32_t>(scaled < 0.0 ? scaled - 0.5 : scaled + 0.5));
        }
    }
    return spans;
}

std::uint8_t apply(const std::uint8_t* source, std::int32_t stride, const Span& span) {
    std::int64_t sum = kRounding;
    for (std::size_t i = 0; i < span.weights.size(); ++i)
        sum += static_cast<std::int64_t>(
                   source[static_cast<std::ptrdiff_t>(span.first + static_cast<std::int32_t>(i)) *
                          stride]) *
               span.weights[i];
    if (sum <= 0)
        return 0;
    return static_cast<std::uint8_t>(std::min<std::int64_t>(sum >> kPrecisionBits, 255));
}

// One 8-bit pass along the width: height x width -> height x output_width.
std::vector<std::uint8_t> resize_rows(const std::uint8_t* rgb, std::int32_t height,
                                      std::int32_t width, std::int32_t output_width) {
    const auto spans = plan(width, output_width);
    std::vector<std::uint8_t> output(static_cast<std::size_t>(height) * output_width * 3U);
    for (std::int32_t y = 0; y < height; ++y)
        for (std::int32_t x = 0; x < output_width; ++x)
            for (std::int32_t c = 0; c < 3; ++c)
                output[(static_cast<std::size_t>(y) * output_width + x) * 3U + c] =
                    apply(rgb + static_cast<std::size_t>(y) * width * 3U + c, 3,
                          spans[static_cast<std::size_t>(x)]);
    return output;
}

// One 8-bit pass along the height: height x width -> output_height x width.
std::vector<std::uint8_t> resize_columns(const std::uint8_t* rgb, std::int32_t height,
                                         std::int32_t width, std::int32_t output_height) {
    const auto spans = plan(height, output_height);
    std::vector<std::uint8_t> output(static_cast<std::size_t>(output_height) * width * 3U);
    for (std::int32_t y = 0; y < output_height; ++y)
        for (std::int32_t x = 0; x < width; ++x)
            for (std::int32_t c = 0; c < 3; ++c)
                output[(static_cast<std::size_t>(y) * width + x) * 3U + c] =
                    apply(rgb + static_cast<std::size_t>(x) * 3U + c, width * 3,
                          spans[static_cast<std::size_t>(y)]);
    return output;
}

// get_all_supported_aspect_ratios: (rows, columns) grids of at most max tiles.
std::vector<std::pair<std::int32_t, std::int32_t>> supported_grids(std::int32_t max_tiles) {
    std::vector<std::pair<std::int32_t, std::int32_t>> grids;
    for (std::int32_t a = 1; a <= max_tiles; ++a)
        for (std::int32_t b = 1; b <= max_tiles; ++b)
            if (a * b <= max_tiles)
                grids.emplace_back(a, b);
    return grids;
}

} // namespace

std::vector<std::uint8_t> resize_pillow_bilinear(const std::uint8_t* rgb, std::int32_t height,
                                                 std::int32_t width, std::int32_t output_height,
                                                 std::int32_t output_width) {
    if (rgb == nullptr || height <= 0 || width <= 0 || output_height <= 0 || output_width <= 0)
        throw std::invalid_argument("Mllama resize requires non-empty images");
    // Pillow skips a pass whose size does not change, and runs the height pass
    // first when the height shrinks by more than twice as much as the width.
    // Each pass rounds to 8 bits, so the order changes the result.
    const bool need_rows = output_width != width;
    const bool need_columns = output_height != height;
    const std::int64_t shrink_height = std::int64_t{height} - output_height;
    const std::int64_t shrink_width = std::int64_t{width} - output_width;
    const bool rows_first = !(shrink_height > 0 && shrink_height > shrink_width * 2);
    if (!need_rows && !need_columns)
        return std::vector<std::uint8_t>(rgb, rgb + static_cast<std::size_t>(height) * width * 3U);
    if (!need_columns)
        return resize_rows(rgb, height, width, output_width);
    if (!need_rows)
        return resize_columns(rgb, height, width, output_height);
    if (rows_first) {
        const auto rows = resize_rows(rgb, height, width, output_width);
        return resize_columns(rows.data(), height, output_width, output_height);
    }
    const auto columns = resize_columns(rgb, height, width, output_height);
    return resize_rows(columns.data(), output_height, width, output_width);
}

TileLayout tile_layout(std::int32_t height, std::int32_t width, const ImageProcessing& config) {
    if (height <= 0 || width <= 0 || config.tile_size <= 0 || config.max_image_tiles <= 0)
        throw std::invalid_argument("Mllama tiling requires a non-empty image and tile size");
    const auto grids = supported_grids(config.max_image_tiles);
    const double tile = config.tile_size;
    // get_optimal_tiled_canvas, in the reference's float64 arithmetic: the
    // smallest upscale, else the mildest downscale; ties take the least area.
    std::vector<double> scales;
    for (const auto& [rows, columns] : grids) {
        const double scale_h = rows * tile / height;
        const double scale_w = columns * tile / width;
        scales.push_back(scale_w > scale_h ? scale_h : scale_w);
    }
    double selected = std::numeric_limits<double>::infinity();
    for (const double scale : scales)
        if (scale >= 1.0)
            selected = std::min(selected, scale);
    if (std::isinf(selected)) {
        selected = -std::numeric_limits<double>::infinity();
        for (const double scale : scales)
            selected = std::max(selected, scale);
    }
    std::size_t best = grids.size();
    for (std::size_t i = 0; i < grids.size(); ++i) {
        if (scales[i] != selected)
            continue;
        const auto area = std::int64_t{grids[i].first} * grids[i].second;
        if (best == grids.size() || area < std::int64_t{grids[best].first} * grids[best].second)
            best = i;
    }
    TileLayout layout;
    layout.tile_rows = grids[best].first;
    layout.tile_columns = grids[best].second;
    // get_image_size_fit_to_canvas.
    const double canvas_height = layout.tile_rows * tile;
    const double canvas_width = layout.tile_columns * tile;
    const double target_width = std::clamp(static_cast<double>(width), tile, canvas_width);
    const double target_height = std::clamp(static_cast<double>(height), tile, canvas_height);
    const double scale_h = target_height / height;
    const double scale_w = target_width / width;
    if (scale_w < scale_h) {
        layout.resized_width = static_cast<std::int32_t>(target_width);
        const auto scaled = static_cast<std::int64_t>(std::floor(height * scale_w));
        layout.resized_height = static_cast<std::int32_t>(
            std::min<double>(scaled == 0 ? 1 : static_cast<double>(scaled), target_height));
    } else {
        layout.resized_height = static_cast<std::int32_t>(target_height);
        const auto scaled = static_cast<std::int64_t>(std::floor(width * scale_h));
        layout.resized_width = static_cast<std::int32_t>(
            std::min<double>(scaled == 0 ? 1 : static_cast<double>(scaled), target_width));
    }
    return layout;
}

TiledImage preprocess_image(const std::uint8_t* rgb, std::int32_t height, std::int32_t width,
                            const ImageProcessing& config) {
    if (!(config.rescale_factor > 0.0))
        throw std::invalid_argument("Mllama rescale factor must be positive");
    for (const float value : config.std)
        if (value == 0.0F || !std::isfinite(value))
            throw std::invalid_argument("Mllama image std must be finite and non-zero");
    const auto layout = tile_layout(height, width, config);
    const auto resized =
        resize_pillow_bilinear(rgb, height, width, layout.resized_height, layout.resized_width);
    const std::size_t tile = static_cast<std::size_t>(config.tile_size);
    const std::size_t plane = tile * tile;
    TiledImage result;
    result.num_tiles = layout.tile_rows * layout.tile_columns;
    result.pixel_values.assign(static_cast<std::size_t>(config.max_image_tiles) * 3U * plane, 0.0F);
    result.aspect_ratio_mask.assign(static_cast<std::size_t>(config.max_image_tiles), 0);
    std::fill_n(result.aspect_ratio_mask.begin(), result.num_tiles, 1);
    const auto grids = supported_grids(config.max_image_tiles);
    for (std::size_t i = 0; i < grids.size(); ++i)
        if (grids[i].first == layout.tile_rows && grids[i].second == layout.tile_columns)
            result.aspect_ratio_id = static_cast<std::int32_t>(i) + 1;
    // The canvas is padded with 8-bit zeros before rescaling and
    // normalization, so padding pixels normalize like black ones.
    for (std::int32_t row = 0; row < layout.tile_rows; ++row)
        for (std::int32_t column = 0; column < layout.tile_columns; ++column) {
            float* output =
                result.pixel_values.data() +
                static_cast<std::size_t>(row * layout.tile_columns + column) * 3U * plane;
            for (std::size_t y = 0; y < tile; ++y)
                for (std::size_t x = 0; x < tile; ++x) {
                    const auto source_y = static_cast<std::int32_t>(row * tile + y);
                    const auto source_x = static_cast<std::int32_t>(column * tile + x);
                    const bool inside =
                        source_y < layout.resized_height && source_x < layout.resized_width;
                    for (std::size_t c = 0; c < 3; ++c) {
                        const std::uint8_t byte =
                            inside ? resized[(static_cast<std::size_t>(source_y) *
                                                  static_cast<std::size_t>(layout.resized_width) +
                                              static_cast<std::size_t>(source_x)) *
                                                 3U +
                                             c]
                                   : 0;
                        const auto value =
                            static_cast<float>(static_cast<double>(byte) * config.rescale_factor);
                        output[c * plane + y * tile + x] = (value - config.mean[c]) / config.std[c];
                    }
                }
        }
    return result;
}

} // namespace trtmc::mllama
