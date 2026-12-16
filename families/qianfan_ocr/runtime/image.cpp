/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/qianfan_ocr/runtime/image.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace trtmc::qianfan_ocr {
namespace {

// The resize below (cubic, make_filter, the two passes) is adapted from PyTorch's
// UpSampleKernel.cpp, which derives it from Pillow-SIMD; see the family NOTICE.
// PyTorch's antialiasing bicubic filter (a = -0.5, as Pillow).
double cubic(double x) {
    constexpr double a = -0.5;
    x = std::abs(x);
    if (x < 1.0)
        return ((a + 2) * x - (a + 3)) * x * x + 1;
    if (x < 2.0)
        return ((a * x - 5 * a) * x + 8 * a) * x - 4 * a;
    return 0.0;
}

struct Filter {
    int taps{0};
    int precision{0};
    std::vector<int> start;
    std::vector<int> size;
    std::vector<std::int32_t> weights; // [out, taps], int16 range
};

// Index ranges and int16 weights as PyTorch's _compute_index_ranges_int16_weights.
Filter make_filter(int in_size, int out_size) {
    const double scale = static_cast<double>(in_size) / out_size;
    const double support = scale >= 1.0 ? 2.0 * scale : 2.0;
    const double invscale = scale >= 1.0 ? 1.0 / scale : 1.0;
    Filter filter;
    filter.taps = static_cast<int>(std::ceil(support)) * 2 + 1;
    filter.start.resize(out_size);
    filter.size.resize(out_size);
    std::vector<double> weights(static_cast<std::size_t>(out_size) * filter.taps, 0.0);
    double largest = 0.0;
    for (int i = 0; i < out_size; ++i) {
        const double center = scale * (i + 0.5);
        const auto xmin =
            std::max<std::int64_t>(static_cast<std::int64_t>(center - support + 0.5), 0);
        auto xsize =
            std::min<std::int64_t>(static_cast<std::int64_t>(center + support + 0.5), in_size) -
            xmin;
        xsize = std::clamp<std::int64_t>(xsize, 0, filter.taps);
        double* row = weights.data() + static_cast<std::size_t>(i) * filter.taps;
        double total = 0.0;
        for (std::int64_t j = 0; j < xsize; ++j) {
            row[j] = cubic((static_cast<double>(j + xmin) - center + 0.5) * invscale);
            total += row[j];
        }
        if (total != 0.0) {
            for (std::int64_t j = 0; j < xsize; ++j) {
                row[j] /= total;
                largest = std::max(largest, row[j]);
            }
        }
        filter.start[i] = static_cast<int>(xmin);
        filter.size[i] = static_cast<int>(xsize);
    }
    for (filter.precision = 0; filter.precision < 22; ++filter.precision) {
        const int next = static_cast<int>(0.5 + largest * (1 << (filter.precision + 1)));
        if (next >= (1 << 15))
            break;
    }
    filter.weights.resize(weights.size());
    for (std::size_t k = 0; k < weights.size(); ++k) {
        const double value = weights[k] * (1 << filter.precision);
        filter.weights[k] =
            value < 0 ? static_cast<int>(-0.5 + value) : static_cast<int>(0.5 + value);
    }
    if (filter.precision < 1)
        throw std::runtime_error("qianfan_ocr resize filter has no fixed-point precision");
    return filter;
}

std::uint8_t clip8(std::int64_t value, int precision) {
    return static_cast<std::uint8_t>(std::clamp<std::int64_t>(value >> precision, 0, 255));
}

std::vector<std::uint8_t> resample_rows(const std::vector<std::uint8_t>& src, int height, int width,
                                        int out_width) {
    const auto filter = make_filter(width, out_width);
    std::vector<std::uint8_t> out(static_cast<std::size_t>(height) * out_width * 3);
    for (int y = 0; y < height; ++y) {
        const std::uint8_t* in_row = src.data() + static_cast<std::size_t>(y) * width * 3;
        for (int x = 0; x < out_width; ++x) {
            const std::int32_t* w =
                filter.weights.data() + static_cast<std::size_t>(x) * filter.taps;
            for (int c = 0; c < 3; ++c) {
                std::int64_t acc = std::int64_t{1} << (filter.precision - 1);
                for (int k = 0; k < filter.size[x]; ++k)
                    acc += static_cast<std::int64_t>(w[k]) * in_row[(filter.start[x] + k) * 3 + c];
                out[(static_cast<std::size_t>(y) * out_width + x) * 3 + c] =
                    clip8(acc, filter.precision);
            }
        }
    }
    return out;
}

std::vector<std::uint8_t> resample_columns(const std::vector<std::uint8_t>& src, int height,
                                           int width, int out_height) {
    const auto filter = make_filter(height, out_height);
    const std::size_t stride = static_cast<std::size_t>(width) * 3;
    std::vector<std::uint8_t> out(static_cast<std::size_t>(out_height) * stride);
    for (int y = 0; y < out_height; ++y) {
        const std::int32_t* w = filter.weights.data() + static_cast<std::size_t>(y) * filter.taps;
        for (std::size_t x = 0; x < stride; ++x) {
            std::int64_t acc = std::int64_t{1} << (filter.precision - 1);
            for (int k = 0; k < filter.size[y]; ++k)
                acc += static_cast<std::int64_t>(w[k]) * src[(filter.start[y] + k) * stride + x];
            out[static_cast<std::size_t>(y) * stride + x] = clip8(acc, filter.precision);
        }
    }
    return out;
}

std::vector<std::uint8_t> to_rgb8(const internal::ImageView& image) {
    if (image.data == nullptr || image.height == 0 || image.width == 0)
        throw std::invalid_argument("qianfan_ocr image is empty");
    if (image.channels != 3)
        throw std::invalid_argument("qianfan_ocr accepts RGB images with exactly 3 channels");
    if (image.height > 32768 || image.width > 32768 ||
        std::uint64_t{image.height} * image.width > (std::uint64_t{1} << 26))
        throw std::invalid_argument("qianfan_ocr image dimensions are too large");
    const std::uint64_t count = std::uint64_t{image.height} * image.width * 3;
    const bool uint8 = image.format == internal::ImageFormat::UInt8;
    if (!uint8 && image.format != internal::ImageFormat::Float32)
        throw std::invalid_argument("qianfan_ocr accepts UInt8 or Float32 RGB images");
    // Checked before allocating: a view whose dimensions exceed its buffer is refused, never
    // allocated for.
    const std::uint64_t element = uint8 ? 1 : sizeof(float);
    if (image.byte_size % element != 0 || image.byte_size / element != count)
        throw std::invalid_argument("qianfan_ocr image byte size does not match its dimensions");
    std::vector<std::uint8_t> pixels(static_cast<std::size_t>(count));
    if (uint8) {
        std::memcpy(pixels.data(), image.data, pixels.size());
        return pixels;
    }
    const auto* bytes = static_cast<const unsigned char*>(image.data);
    for (std::size_t i = 0; i < pixels.size(); ++i) {
        float value;
        std::memcpy(&value, bytes + i * sizeof(float), sizeof(float));
        if (!std::isfinite(value) || value < 0.0F || value > 1.0F)
            throw std::invalid_argument("qianfan_ocr float pixels must be finite and in [0, 1]");
        // The processor reads 8-bit images; float pixels are quantized to that grid.
        pixels[i] = static_cast<std::uint8_t>(std::lround(value * 255.0F));
    }
    return pixels;
}

std::vector<std::uint8_t> resize_bicubic(const std::vector<std::uint8_t>& rgb, int height,
                                         int width, int out_height, int out_width) {
    if (rgb.size() != static_cast<std::size_t>(height) * width * 3 || out_height <= 0 ||
        out_width <= 0)
        throw std::invalid_argument("qianfan_ocr resize received inconsistent sizes");
    std::vector<std::uint8_t> current = rgb;
    if (out_width != width)
        current = resample_rows(current, height, width, out_width);
    if (out_height != height)
        current = resample_columns(current, height, out_width, out_height);
    return current;
}

} // namespace

TileGrid tile_grid(int height, int width, const ImageConfig& config) {
    if (height <= 0 || width <= 0)
        throw std::invalid_argument("qianfan_ocr image dimensions must be positive");
    const double aspect = static_cast<double>(width) / height;
    const double area = static_cast<double>(width) * height;
    const double tile_area = static_cast<double>(config.image_size) * config.image_size;
    double best_diff = std::numeric_limits<double>::infinity();
    TileGrid best;
    for (int cells = config.min_tiles; cells <= config.max_tiles; ++cells) {
        for (int columns = 1; columns <= cells; ++columns) {
            if (cells % columns != 0)
                continue;
            const int rows = cells / columns;
            const double diff = std::abs(aspect - static_cast<double>(columns) / rows);
            if (diff < best_diff || (diff == best_diff && area > tile_area * cells / 2.0)) {
                best = {columns, rows};
                best_diff = diff;
            }
        }
    }
    return best;
}

std::vector<float> preprocess_image(const internal::ImageView& image, const ImageConfig& config,
                                    TileGrid grid) {
    const auto rgb = to_rgb8(image);
    const int height = static_cast<int>(image.height), width = static_cast<int>(image.width);
    const int size = config.image_size;
    const int patch = config.patch_size;
    const int canvas_width = size * grid.columns;
    const auto canvas = resize_bicubic(rgb, height, width, size * grid.rows, canvas_width);
    std::vector<float> output;
    output.reserve(static_cast<std::size_t>(grid.tiles()) * size * size * 3);
    std::array<float, 3> shift{}, divisor{};
    for (int c = 0; c < 3; ++c) {
        shift[c] = config.mean[c] * 255.0F;
        divisor[c] = config.std[c] * 255.0F;
    }

    const auto append = [&](const std::vector<std::uint8_t>& pixels, int stride, int top,
                            int left) {
        for (int row = 0; row < size; row += patch)
            for (int col = 0; col < size; col += patch)
                for (int c = 0; c < 3; ++c)
                    for (int dy = 0; dy < patch; ++dy)
                        for (int dx = 0; dx < patch; ++dx) {
                            const auto y = static_cast<std::size_t>(top + row + dy);
                            const auto x = static_cast<std::size_t>(left + col + dx);
                            const float value = pixels[(y * stride + x) * 3 + c];
                            output.push_back((value - shift[c]) / divisor[c]);
                        }
    };
    for (int row = 0; row < grid.rows; ++row)
        for (int col = 0; col < grid.columns; ++col)
            append(canvas, canvas_width, row * size, col * size);
    if (grid.cells() > 1)
        append(resize_bicubic(rgb, height, width, size, size), size, 0, 0);
    return output;
}

} // namespace trtmc::qianfan_ocr
