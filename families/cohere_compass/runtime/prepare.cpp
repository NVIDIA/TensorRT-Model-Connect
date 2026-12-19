/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "prepare.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace trtmc::cohere_compass {
namespace {

constexpr int kMaximumSourcePixels = 16777216;

int round_to_multiple(int value, int factor) {
    const int quotient = value / factor;
    const int remainder = value % factor;
    const bool up = remainder * 2 > factor || (remainder * 2 == factor && quotient % 2 != 0);
    return (quotient + static_cast<int>(up)) * factor;
}

std::pair<int, int> resized_shape(int h, int w, const VisionConfig& cfg) {
    const int factor = cfg.patch * cfg.merge;
    if (std::max(h, w) > 200 * std::min(h, w))
        throw std::invalid_argument("image aspect ratio exceeds 200:1");
    int rh = round_to_multiple(h, factor);
    int rw = round_to_multiple(w, factor);
    if (std::int64_t{rh} * rw > cfg.max_pixels) {
        const double beta = std::sqrt(static_cast<double>(h * w) / cfg.max_pixels);
        rh = std::max(factor, static_cast<int>(std::floor(h / beta / factor)) * factor);
        rw = std::max(factor, static_cast<int>(std::floor(w / beta / factor)) * factor);
    } else if (std::int64_t{rh} * rw < cfg.min_pixels) {
        const double scale = std::sqrt(static_cast<double>(cfg.min_pixels) / (h * w));
        rh = static_cast<int>(std::ceil(h * scale / factor)) * factor;
        rw = static_cast<int>(std::ceil(w * scale / factor)) * factor;
    }
    if (std::int64_t{rh / cfg.patch} * (rw / cfg.patch) > cfg.max_patches)
        throw std::invalid_argument("image exceeds the bundle's vision profile");
    return {rh, rw};
}

std::vector<std::uint8_t> rgb(const internal::ImageView& image) {
    if (!image.data || image.height == 0 || image.width == 0 || image.channels != 3 ||
        std::uint64_t{image.height} * image.width > kMaximumSourcePixels)
        throw std::invalid_argument("expected a nonempty packed RGB image");
    const std::size_t count = std::size_t{image.height} * image.width * 3;
    if (image.format == internal::ImageFormat::UInt8 && image.byte_size == count) {
        const auto* start = static_cast<const std::uint8_t*>(image.data);
        return {start, start + count};
    }
    if (image.format != internal::ImageFormat::Float32 ||
        image.byte_size != count * sizeof(float) ||
        reinterpret_cast<std::uintptr_t>(image.data) % alignof(float) != 0)
        throw std::invalid_argument("invalid RGB image storage");
    const auto* start = static_cast<const float*>(image.data);
    std::vector<std::uint8_t> converted(count);
    std::transform(start, start + count, converted.begin(), [](float value) {
        if (!std::isfinite(value) || value < 0 || value > 1)
            throw std::invalid_argument("float RGB values must be finite and in [0, 1]");
        return static_cast<std::uint8_t>(std::lround(value * 255));
    });
    return converted;
}

double bicubic(double distance) {
    const double x = std::abs(distance);
    if (x < 1)
        return ((1.5 * x - 2.5) * x) * x + 1;
    if (x < 2)
        return ((-0.5 * x + 2.5) * x - 4) * x + 2;
    return 0;
}

struct ResizeTap {
    int start;
    std::vector<int> weights;
};

struct ResizeAxis {
    int unit;
    std::vector<ResizeTap> taps;
};

ResizeAxis resize_axis(int input, int output) {
    const double scale = double(input) / output;
    const double filter_scale = std::max(1.0, scale);
    const double radius = 2 * filter_scale;
    std::vector<std::vector<double>> weights;
    ResizeAxis axis{};
    double peak = 0;
    for (int i = 0; i < output; ++i) {
        const double center = (i + 0.5) * scale;
        const int first = std::max(0, int(center - radius + 0.5));
        const int last = std::min(input, int(center + radius + 0.5));
        auto& coefficients = weights.emplace_back();
        double total = 0;
        for (int tap = first; tap < last; ++tap) {
            const double weight = bicubic((tap + 0.5 - center) / filter_scale);
            coefficients.push_back(weight);
            total += weight;
        }
        for (auto& weight : coefficients) {
            weight /= total;
            peak = std::max(peak, weight);
        }
        axis.taps.push_back({first, {}});
    }
    // Quantize each axis before accumulation to preserve the reference uint8 resize rounding.
    axis.unit = 1;
    while (axis.unit < (1 << 22) && peak * (2 * axis.unit) + 0.5 < (1 << 15))
        axis.unit *= 2;
    for (std::size_t i = 0; i < weights.size(); ++i)
        for (const auto weight : weights[i])
            axis.taps[i].weights.push_back(static_cast<int>(std::lround(weight * axis.unit)));
    return axis;
}

std::uint8_t resample_pixel(const std::uint8_t* start, std::size_t stride, const ResizeTap& tap,
                            int unit) {
    int accumulated = unit / 2;
    for (std::size_t i = 0; i < tap.weights.size(); ++i)
        accumulated += tap.weights[i] * start[(tap.start + i) * stride];
    return static_cast<std::uint8_t>(std::clamp(accumulated / unit, 0, 255));
}

std::vector<std::uint8_t> resize_rgb(std::vector<std::uint8_t> pixels, int source_height,
                                     int source_width, int height, int width) {
    const auto row_bytes = std::size_t(width) * 3;
    if (source_width != width) {
        const auto axis = resize_axis(source_width, width);
        std::vector<std::uint8_t> rows(std::size_t(source_height) * row_bytes);
        for (int y = 0; y < source_height; ++y) {
            const auto* source = pixels.data() + std::size_t(y) * source_width * 3;
            for (int x = 0; x < width; ++x)
                for (int c = 0; c < 3; ++c)
                    rows[y * row_bytes + 3 * x + c] =
                        resample_pixel(source + c, 3, axis.taps[x], axis.unit);
        }
        pixels.swap(rows);
    }
    if (source_height == height)
        return pixels;
    const auto axis = resize_axis(source_height, height);
    std::vector<std::uint8_t> result(std::size_t(height) * row_bytes);
    for (int y = 0; y < height; ++y)
        for (std::size_t i = 0; i < row_bytes; ++i)
            result[y * row_bytes + i] =
                resample_pixel(pixels.data() + i, row_bytes, axis.taps[y], axis.unit);
    return result;
}

void patch(VisionInput& output, const std::vector<std::uint8_t>& rgb, int image_width, int row,
           int col, const VisionConfig& cfg) {
    for (int channel = 0; channel < 3; ++channel)
        for (int time = 0; time < cfg.temporal; ++time)
            for (int y = 0; y < cfg.patch; ++y)
                for (int x = 0; x < cfg.patch; ++x) {
                    const auto index =
                        ((row * cfg.patch + y) * image_width + col * cfg.patch + x) * 3;
                    output.patches.push_back(2.0F * (rgb[index + channel] * (1.0F / 255.0F)) -
                                             1.0F);
                }
}

void interpolation(VisionInput& output, int row, int col, int side) {
    const float y = static_cast<float>(row * (side - 1)) / std::max(1, output.grid_h - 1);
    const float x = static_cast<float>(col * (side - 1)) / std::max(1, output.grid_w - 1);
    const int top = static_cast<int>(y), left = static_cast<int>(x);
    const int bottom = std::min(top + 1, side - 1), right = std::min(left + 1, side - 1);
    const float dy = y - top, dx = x - left;
    output.position_indices.insert(
        output.position_indices.end(),
        {top * side + left, top * side + right, bottom * side + left, bottom * side + right});
    output.position_factors.insert(output.position_factors.end(),
                                   {(1 - dy) * (1 - dx), (1 - dy) * dx, dy * (1 - dx), dy * dx});
}

void vision_rotary(VisionInput& output, int row, int col, int dim) {
    const int quarter = dim / 4;
    for (int i = 0; i < dim; ++i) {
        const int position = (i / quarter) % 2 == 0 ? row : col;
        const float angle =
            position * std::pow(10000.0F, -static_cast<float>(i % quarter) / quarter);
        output.cosines.push_back(std::cos(angle));
        output.sines.push_back(std::sin(angle));
    }
}

} // namespace

VisionInput prepare_image(const internal::ImageView& image, const VisionConfig& cfg) {
    auto pixels = rgb(image);
    const auto [height, width] = resized_shape(image.height, image.width, cfg);
    pixels = resize_rgb(std::move(pixels), image.height, image.width, height, width);

    VisionInput output{};
    output.grid_h = height / cfg.patch;
    output.grid_w = width / cfg.patch;
    const auto patches = std::size_t(output.grid_h) * output.grid_w;
    output.patches.reserve(patches * cfg.patch * cfg.patch * cfg.temporal * 3);
    for (int block_y = 0; block_y < output.grid_h; block_y += cfg.merge)
        for (int block_x = 0; block_x < output.grid_w; block_x += cfg.merge)
            for (int y = block_y; y < block_y + cfg.merge; ++y)
                for (int x = block_x; x < block_x + cfg.merge; ++x) {
                    patch(output, pixels, width, y, x, cfg);
                    interpolation(output, y, x, cfg.position_side);
                    vision_rotary(output, y, x, cfg.head_dim);
                }
    return output;
}

std::vector<Position> text_positions(int before, int height, int width, int after) {
    std::vector<Position> positions;
    for (int i = 0; i < before; ++i)
        positions.push_back({i, i, i});
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x)
            positions.push_back({before, before + y, before + x});
    for (int i = before + std::max(height, width); after > 0; --after, ++i)
        positions.push_back({i, i, i});
    return positions;
}

void text_rope(const std::vector<Position>& positions, const std::vector<int>& axes, float theta,
               std::vector<float>& cosines, std::vector<float>& sines) {
    const std::size_t dim = 2 * axes.size();
    cosines.resize(positions.size() * dim);
    sines.resize(positions.size() * dim);
    for (std::size_t row = 0; row < positions.size(); ++row)
        for (std::size_t j = 0; j < axes.size(); ++j) {
            const float angle = positions[row][axes[j]] * std::pow(theta, -float(j) / axes.size());
            const auto index = row * dim + j;
            cosines[index] = cosines[index + axes.size()] = std::cos(angle);
            sines[index] = sines[index + axes.size()] = std::sin(angle);
        }
}

std::vector<float> attention_mask(int length, int window) {
    std::vector<float> mask(std::size_t(length) * length, -std::numeric_limits<float>::infinity());
    for (int row = 0; row < length; ++row) {
        const int first = std::max(0, row - window + 1);
        std::fill_n(mask.data() + std::size_t(row) * length + first, row - first + 1, 0.0F);
    }
    return mask;
}

} // namespace trtmc::cohere_compass
