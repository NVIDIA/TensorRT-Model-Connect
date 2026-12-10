/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/llava_next/runtime/image_layout.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace trtmc::llava_next {

namespace {

// Pillow's bicubic resize, reproduced coefficient for coefficient: the
// reference processor resamples with PIL (resample=3), and a float bilinear or
// a Catmull-Rom cubic lands a few least-significant bits away on every pixel,
// which is enough to move the last digits of a cosine.
constexpr std::int32_t kPillowPrecisionBits = 22;
constexpr std::int64_t kPillowScale = std::int64_t{1} << kPillowPrecisionBits;
constexpr std::int64_t kPillowRounding = std::int64_t{1} << (kPillowPrecisionBits - 1);

struct PillowSpan {
    std::int32_t first{0};
    std::vector<std::int32_t> weights;
};

double pillow_cubic(double value) {
    constexpr double kA = -0.5;
    value = std::abs(value);
    if (value < 1.0)
        return ((kA + 2.0) * value - (kA + 3.0)) * value * value + 1.0;
    if (value < 2.0)
        return ((kA * value - 5.0 * kA) * value + 8.0 * kA) * value - 4.0 * kA;
    return 0.0;
}

std::vector<PillowSpan> make_pillow_plan(std::int32_t input_size, std::int32_t output_size) {
    const double scale = static_cast<double>(input_size) / output_size;
    const double filter_scale = std::max(scale, 1.0);
    const double support = 2.0 * filter_scale;
    const double inverse_filter_scale = 1.0 / filter_scale;
    std::vector<PillowSpan> plan(static_cast<std::size_t>(output_size));
    for (std::int32_t output_index = 0; output_index < output_size; ++output_index) {
        const double center = (static_cast<double>(output_index) + 0.5) * scale;
        const auto first =
            std::max<std::int32_t>(0, static_cast<std::int32_t>(center - support + 0.5));
        const auto end =
            std::min<std::int32_t>(input_size, static_cast<std::int32_t>(center + support + 0.5));
        if (end <= first)
            throw std::runtime_error("LLaVA-NeXT resize produced empty support");

        auto& span = plan[static_cast<std::size_t>(output_index)];
        span.first = first;
        std::vector<double> floating(static_cast<std::size_t>(end - first));
        double total = 0.0;
        for (std::int32_t index = first; index < end; ++index) {
            const double weight =
                pillow_cubic((static_cast<double>(index) - center + 0.5) * inverse_filter_scale);
            floating[static_cast<std::size_t>(index - first)] = weight;
            total += weight;
        }
        if (!std::isfinite(total) || total == 0.0)
            throw std::runtime_error("LLaVA-NeXT resize has invalid coefficients");
        span.weights.reserve(floating.size());
        for (double weight : floating) {
            const double scaled = weight / total * static_cast<double>(kPillowScale);
            if (!std::isfinite(scaled) ||
                scaled < static_cast<double>(std::numeric_limits<std::int32_t>::min()) ||
                scaled > static_cast<double>(std::numeric_limits<std::int32_t>::max())) {
                throw std::runtime_error("LLaVA-NeXT resize coefficient overflowed");
            }
            span.weights.push_back(
                static_cast<std::int32_t>(scaled < 0.0 ? scaled - 0.5 : scaled + 0.5));
        }
    }
    return plan;
}

std::uint8_t apply_pillow_span(const std::uint8_t* source, std::int32_t stride,
                               const PillowSpan& span) {
    std::int64_t sum = kPillowRounding;
    for (std::size_t index = 0; index < span.weights.size(); ++index) {
        sum += static_cast<std::int64_t>(
                   source[(span.first + static_cast<std::int32_t>(index)) * stride]) *
               span.weights[index];
    }
    if (sum <= 0)
        return 0;
    return static_cast<std::uint8_t>(std::min<std::int64_t>(sum >> kPillowPrecisionBits, 255));
}

std::vector<std::uint8_t> filter_axis(const std::vector<std::uint8_t>& source, int32_t height,
                                      int32_t width, int32_t target, bool horizontal) {
    const auto plan = make_pillow_plan(horizontal ? width : height, target);
    const int32_t output_h = horizontal ? height : target;
    const int32_t output_w = horizontal ? target : width;
    const int32_t stride = horizontal ? 3 : 3 * width;
    std::vector<std::uint8_t> result(static_cast<std::size_t>(output_h) * output_w * 3);
    for (int32_t y = 0; y < output_h; ++y) {
        for (int32_t x = 0; x < output_w; ++x) {
            const auto& span = plan[horizontal ? x : y];
            const auto source_offset = horizontal ? static_cast<std::size_t>(y) * width * 3
                                                  : static_cast<std::size_t>(x) * 3;
            const auto output_offset = (static_cast<std::size_t>(y) * output_w + x) * 3;
            for (int32_t c = 0; c < 3; ++c) {
                result[output_offset + c] =
                    apply_pillow_span(source.data() + source_offset + c, stride, span);
            }
        }
    }
    return result;
}

std::vector<float> resize_pillow_bicubic(const float* source, int32_t input_h, int32_t input_w,
                                         int32_t output_h, int32_t output_w) {
    std::vector<std::uint8_t> bytes(static_cast<std::size_t>(input_h) * input_w * 3);
    std::transform(source, source + bytes.size(), bytes.begin(),
                   [](float value) { return static_cast<std::uint8_t>(std::lround(value * 255)); });

    // Pillow 13 picks the smaller intermediate when vertical decimation is
    // comparatively large. The integer rounding between passes makes the order visible.
    const int32_t removed_rows = input_h - output_h;
    const int32_t removed_columns = input_w - output_w;
    const bool vertical_first = removed_rows > 0 && removed_rows > 2 * removed_columns;
    if (vertical_first) {
        bytes = filter_axis(bytes, input_h, input_w, output_h, false);
        if (input_w != output_w)
            bytes = filter_axis(bytes, output_h, input_w, output_w, true);
    } else {
        if (input_w != output_w)
            bytes = filter_axis(bytes, input_h, input_w, output_w, true);
        if (input_h != output_h)
            bytes = filter_axis(bytes, input_h, output_w, output_h, false);
    }

    std::vector<float> output(bytes.size());
    std::transform(bytes.begin(), bytes.end(), output.begin(),
                   [](std::uint8_t value) { return static_cast<float>(value) / 255.0F; });
    return output;
}

constexpr std::array<float, 3> kMean{0.48145466F, 0.4578275F, 0.40821073F};
constexpr std::array<float, 3> kStd{0.26862954F, 0.26130258F, 0.27577711F};

std::vector<float> normalize(const std::vector<float>& rgb, int32_t side) {
    const auto plane = static_cast<std::size_t>(side) * side;
    std::vector<float> chw(rgb.size());
    for (std::size_t row = 0; row < plane; ++row)
        for (std::size_t channel = 0; channel < 3; ++channel)
            chw[channel * plane + row] = (rgb[row * 3 + channel] - kMean[channel]) / kStd[channel];
    return chw;
}

GridSize fit(GridSize source, GridSize target, bool round_up) {
    const double scale_w = static_cast<double>(target.width) / source.width;
    const double scale_h = static_cast<double>(target.height) / source.height;
    if (!round_up) {
        const double scale = std::min(scale_w, scale_h);
        return {static_cast<int32_t>(source.height * scale),
                static_cast<int32_t>(source.width * scale)};
    }

    // Match the processor's double multiply before taking the ceiling.
    if (scale_w < scale_h)
        return {std::min(static_cast<int32_t>(std::ceil(source.height * scale_w)), target.height),
                target.width};
    return {target.height,
            std::min(static_cast<int32_t>(std::ceil(source.width * scale_h)), target.width)};
}

int32_t retained_extent(int64_t numerator, int64_t denominator) {
    // Implement int(round(numerator / denominator, 7)) without cancelling
    // nearby floating-point values. Image dimension validation bounds the product.
    constexpr int64_t precision = 10000000;
    return static_cast<int32_t>(((numerator * precision + denominator / 2) / denominator) /
                                precision);
}
} // namespace

std::size_t ImageLayout::tile_count() const {
    return 1 + static_cast<std::size_t>(canvas.height / tile) * (canvas.width / tile);
}

std::size_t ImageLayout::feature_count() const {
    return static_cast<std::size_t>(feature_side) * feature_side +
           static_cast<std::size_t>(bottom - top) * (right - left + 1);
}

ImageLayout image_layout(int32_t height, int32_t width, int32_t tile, int32_t patch,
                         Span<const GridSize> grids) {
    if (height <= 0 || width <= 0 || height > 16384 || width > 16384 ||
        static_cast<int64_t>(height) * width > 16777216 || tile <= 0 || tile > 336 || patch <= 0 ||
        tile % patch != 0 || grids.empty())
        throw std::invalid_argument("Invalid LLaVA-NeXT image or patch dimensions");

    const GridSize original{height, width};
    GridSize best{};
    int64_t best_effective = -1;
    int64_t best_waste = std::numeric_limits<int64_t>::max();
    for (const auto grid : grids) {
        if (grid.height <= 0 || grid.width <= 0 || grid.height > 4 * tile ||
            grid.width > 4 * tile || grid.height % tile || grid.width % tile)
            throw std::invalid_argument("Invalid LLaVA-NeXT image grid");
        const auto scaled = fit(original, grid, false);
        const auto effective = std::min(static_cast<int64_t>(height) * width,
                                        static_cast<int64_t>(scaled.height) * scaled.width);
        const auto waste = static_cast<int64_t>(grid.height) * grid.width - effective;
        if (effective > best_effective || (effective == best_effective && waste < best_waste)) {
            best = grid;
            best_effective = effective;
            best_waste = waste;
        }
    }
    const auto rows = best.height / patch;
    const auto columns = best.width / patch;
    int32_t top = 0;
    int32_t left = 0;
    if (static_cast<int64_t>(width) * rows > static_cast<int64_t>(columns) * height)
        top = (rows - retained_extent(static_cast<int64_t>(height) * columns, width)) / 2;
    else
        left = (columns - retained_extent(static_cast<int64_t>(width) * rows, height)) / 2;
    return {original, best, tile, tile / patch, top, rows - top, left, columns - left};
}

std::vector<std::vector<float>> preprocess_image(const ImageLayout& layout, Span<const float> rgb) {
    const auto [height, width] = layout.original;
    if (rgb.size() != static_cast<std::size_t>(height) * width * 3 ||
        std::any_of(rgb.begin(), rgb.end(),
                    [](float value) { return !std::isfinite(value) || value < 0 || value > 1; }))
        throw std::invalid_argument("LLaVA-NeXT requires finite unit-range RGB pixels");

    const auto side = layout.tile;
    const auto resized = fit(layout.original, layout.canvas, true);
    const auto local =
        resize_pillow_bicubic(rgb.data(), height, width, resized.height, resized.width);
    const int32_t first_y = (layout.canvas.height - resized.height) / 2;
    const int32_t first_x = (layout.canvas.width - resized.width) / 2;
    std::vector<std::vector<float>> views;
    views.reserve(layout.tile_count());
    views.push_back(normalize(resize_pillow_bicubic(rgb.data(), height, width, side, side), side));

    for (int32_t y = 0; y < layout.canvas.height; y += side) {
        for (int32_t x = 0; x < layout.canvas.width; x += side) {
            std::vector<float> tile(static_cast<std::size_t>(side) * side * 3);
            for (int32_t row = std::max(y, first_y);
                 row < std::min(y + side, first_y + resized.height); ++row) {
                const int32_t start = std::max(x, first_x);
                const int32_t end = std::min(x + side, first_x + resized.width);
                if (start < end) {
                    const auto source = (static_cast<std::size_t>(row - first_y) * resized.width +
                                         start - first_x) *
                                        3;
                    const auto target = (static_cast<std::size_t>(row - y) * side + start - x) * 3;
                    std::copy_n(local.data() + source, (end - start) * 3, tile.data() + target);
                }
            }
            views.push_back(normalize(tile, side));
        }
    }
    return views;
}

std::vector<float> pack_features(const ImageLayout& layout, Span<const float> tiles,
                                 Span<const float> newline) {
    const auto side = layout.feature_side;
    const auto tile_area = static_cast<std::size_t>(side) * side;
    const auto width = newline.size();
    if (width == 0 || width > 4096 || tiles.size() != layout.tile_count() * tile_area * width)
        throw std::invalid_argument("LLaVA-NeXT feature tiles do not match the image layout");

    std::vector<float> rows(tiles.begin(), tiles.begin() + tile_area * width);
    rows.reserve(layout.feature_count() * width);
    const auto grid_width = layout.canvas.width / layout.tile;
    for (int32_t y = layout.top; y < layout.bottom; ++y) {
        for (int32_t x = layout.left; x < layout.right; ++x) {
            const auto tile = 1 + static_cast<std::size_t>(y / side) * grid_width + x / side;
            const auto feature = tile * tile_area + (y % side) * side + x % side;
            const auto begin = tiles.begin() + feature * width;
            rows.insert(rows.end(), begin, begin + width);
        }
        rows.insert(rows.end(), newline.begin(), newline.end());
    }
    return rows;
}
} // namespace trtmc::llava_next
