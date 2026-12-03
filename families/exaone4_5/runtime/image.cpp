/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/exaone4_5/runtime/image.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace trtmc::exaone4_5 {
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
        throw std::runtime_error("exaone4_5 resize filter has no fixed-point precision");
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
        throw std::invalid_argument("exaone4_5 image is empty");
    if (image.channels != 3)
        throw std::invalid_argument("exaone4_5 accepts RGB images with exactly 3 channels");
    if (image.height > 32768 || image.width > 32768 ||
        std::uint64_t{image.height} * image.width > (std::uint64_t{1} << 26))
        throw std::invalid_argument("exaone4_5 image dimensions are too large");
    const std::uint64_t count = std::uint64_t{image.height} * image.width * 3;
    const bool uint8 = image.format == internal::ImageFormat::UInt8;
    if (!uint8 && image.format != internal::ImageFormat::Float32)
        throw std::invalid_argument("exaone4_5 accepts UInt8 or Float32 RGB images");
    // Checked before allocating: a view whose dimensions exceed its buffer is refused, never
    // allocated for.
    const std::uint64_t element = uint8 ? 1 : sizeof(float);
    if (image.byte_size % element != 0 || image.byte_size / element != count)
        throw std::invalid_argument("exaone4_5 image byte size does not match its dimensions");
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
            throw std::invalid_argument("exaone4_5 float pixels must be finite and in [0, 1]");
        // The processor reads 8-bit images; float pixels are quantized to that grid.
        pixels[i] = static_cast<std::uint8_t>(std::lround(value * 255.0F));
    }
    return pixels;
}

std::vector<std::uint8_t> resize_bicubic(const std::vector<std::uint8_t>& rgb, int height,
                                         int width, int out_height, int out_width) {
    if (rgb.size() != static_cast<std::size_t>(height) * width * 3 || out_height <= 0 ||
        out_width <= 0)
        throw std::invalid_argument("exaone4_5 resize received inconsistent sizes");
    std::vector<std::uint8_t> current = rgb;
    if (out_width != width)
        current = resample_rows(current, height, width, out_width);
    if (out_height != height)
        current = resample_columns(current, height, out_width, out_height);
    return current;
}

} // namespace

Grid image_grid(const internal::ImageView& image, const ImageConfig& config) {
    const auto height = image.height;
    const auto width = image.width;
    if (height == 0 || width == 0 || height > 32768 || width > 32768 ||
        std::uint64_t{height} * width > (std::uint64_t{1} << 26))
        throw std::invalid_argument("EXAONE 4.5 image dimensions are invalid");
    if (std::max(height, width) > 200 * std::min(height, width))
        throw std::invalid_argument("EXAONE 4.5 image aspect ratio exceeds 200");
    const int factor = config.patch * config.merge;
    const auto round_even = [factor](std::uint32_t side) {
        const auto quotient = static_cast<int>(side) / factor;
        const auto remainder = static_cast<int>(side) % factor;
        const bool round_up =
            2 * remainder > factor || (2 * remainder == factor && quotient % 2 != 0);
        return std::max(1, quotient + round_up) * factor;
    };
    int out_height = round_even(height), out_width = round_even(width);
    const auto pixels = static_cast<std::int64_t>(out_height) * out_width;
    const double input_pixels = static_cast<double>(height) * width;
    if (pixels > config.max_pixels) {
        const double scale = std::sqrt(input_pixels / config.max_pixels);
        out_height =
            std::max(factor, static_cast<int>(std::floor(height / scale / factor)) * factor);
        out_width = std::max(factor, static_cast<int>(std::floor(width / scale / factor)) * factor);
    } else if (pixels < config.min_pixels) {
        const double scale = std::sqrt(config.min_pixels / input_pixels);
        out_height = static_cast<int>(std::ceil(height * scale / factor)) * factor;
        out_width = static_cast<int>(std::ceil(width * scale / factor)) * factor;
    }
    const auto result_pixels = static_cast<std::int64_t>(out_height) * out_width;
    if (result_pixels < config.min_pixels || result_pixels > config.max_pixels)
        throw std::invalid_argument("EXAONE 4.5 image cannot fit the patch budget");
    return {out_height / config.patch, out_width / config.patch};
}

VisionInput preprocess_image(const internal::ImageView& image, const Grid& grid,
                             const ImageConfig& config) {
    const auto pixels = to_rgb8(image);
    const int output_width = grid.width * config.patch;
    const auto resized =
        resize_bicubic(pixels, image.height, image.width, grid.height * config.patch, output_width);
    const auto rows = static_cast<std::size_t>(grid.rows());
    VisionInput result;
    result.patches.reserve(rows * config.patch_values());
    result.window_ids.reserve(rows);
    result.cos.reserve(rows * (config.head_dim / 2));
    result.sin.reserve(rows * (config.head_dim / 2));
    std::vector<float> inverse(config.head_dim / 4);
    for (std::size_t index = 0; index < inverse.size(); ++index)
        inverse[index] = static_cast<float>(std::pow(10000.0, -double(index) / inverse.size()));
    const int window_span = config.merge * config.window;
    const int windows_across = (grid.width + window_span - 1) / window_span;
    constexpr float mean[] = {0.48145466F, 0.4578275F, 0.40821073F};
    constexpr float stddev[] = {0.26862954F, 0.26130258F, 0.27577711F};
    for (int block_y = 0; block_y < grid.height; block_y += config.merge) {
        for (int block_x = 0; block_x < grid.width; block_x += config.merge) {
            const int window = block_y / window_span * windows_across + block_x / window_span;
            for (int dy = 0; dy < config.merge; ++dy) {
                for (int dx = 0; dx < config.merge; ++dx) {
                    const int py = block_y + dy, px = block_x + dx;
                    result.window_ids.push_back(window);
                    for (int coordinate : {py, px}) {
                        for (float freq : inverse) {
                            const float angle = static_cast<float>(coordinate) * freq;
                            result.cos.push_back(std::cos(angle));
                            result.sin.push_back(std::sin(angle));
                        }
                    }
                    for (int channel = 0; channel < 3; ++channel) {
                        for (int time = 0; time < config.temporal; ++time) {
                            for (int y = 0; y < config.patch; ++y) {
                                for (int x = 0; x < config.patch; ++x) {
                                    const auto row =
                                        static_cast<std::size_t>(py * config.patch + y);
                                    const auto index =
                                        (row * output_width + px * config.patch + x) * 3;
                                    const float scaled = resized[index + channel] * (1.0F / 255.0F);
                                    const float normalized =
                                        (scaled - mean[channel]) / stddev[channel];
                                    std::uint32_t bits;
                                    std::memcpy(&bits, &normalized, sizeof(bits));
                                    const auto rounded = bits + 0x7fffU + ((bits >> 16) & 1);
                                    result.patches.push_back(
                                        static_cast<std::uint16_t>(rounded >> 16));
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    return result;
}

} // namespace trtmc::exaone4_5
