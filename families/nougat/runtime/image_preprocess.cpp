/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/nougat/runtime/image_preprocess.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <utility>

namespace trtmc::nougat {

std::uint8_t reduce_channel(std::uint64_t sum, std::uint64_t count) {
    constexpr auto max_count = std::numeric_limits<std::uint32_t>::max() / 256;
    if (count == 0 || count > max_count || sum > 255 * count)
        throw std::invalid_argument("nougat invalid 8-bit reduction block");
    // Pillow uses a truncated float32 reciprocal with 24 fraction bits for
    // 8-bit reductions. The application uses integer arithmetic.
    constexpr auto scale = static_cast<float>(std::uint32_t{1} << 24);
    const auto multiplier = static_cast<std::uint32_t>(scale / static_cast<float>(count));
    return static_cast<std::uint8_t>(((sum + count / 2) * multiplier) >> 24);
}

namespace {

// Pillow's resampler, coefficient for coefficient: the reference processor
// resizes with PIL, and a float resize lands a few levels away on edges.
constexpr std::int32_t kPrecisionBits = 22;
constexpr double kScale = static_cast<double>(std::int64_t{1} << kPrecisionBits);
constexpr std::int64_t kRounding = std::int64_t{1} << (kPrecisionBits - 1);

struct Span {
    std::int32_t first{0};
    std::vector<std::int32_t> weights;
};

double filter(double value, bool cubic) {
    value = std::abs(value);
    if (!cubic)
        return value < 1.0 ? 1.0 - value : 0.0;
    if (value < 1.0)
        return ((1.5 * value - 2.5) * value) * value + 1.0;
    if (value < 2.0)
        return (((value - 5.0) * value + 8.0) * value - 4.0) * -0.5;
    return 0.0;
}

std::vector<Span> plan(std::int32_t input_size, std::int32_t output_size, bool cubic,
                       double extent) {
    const double scale = extent / output_size;
    const double filter_scale = std::max(scale, 1.0);
    const double support = filter_scale * (cubic ? 2.0 : 1.0);
    // Pillow multiplies by the reciprocal; dividing can differ in the last bit.
    const double inverse_filter_scale = 1.0 / filter_scale;
    std::vector<Span> spans(static_cast<std::size_t>(output_size));
    for (std::int32_t out = 0; out < output_size; ++out) {
        const double center = (out + 0.5) * scale;
        const auto first = std::max(0, static_cast<std::int32_t>(center - support + 0.5));
        const auto end = std::min(input_size, static_cast<std::int32_t>(center + support + 0.5));
        if (end <= first)
            throw std::runtime_error("nougat resize produced an empty filter support");
        std::vector<double> weights(static_cast<std::size_t>(end - first));
        double total = 0.0;
        for (std::int32_t index = first; index < end; ++index) {
            const double weight = filter((index - center + 0.5) * inverse_filter_scale, cubic);
            weights[static_cast<std::size_t>(index - first)] = weight;
            total += weight;
        }
        auto& span = spans[static_cast<std::size_t>(out)];
        span.first = first;
        span.weights.reserve(weights.size());
        for (double weight : weights) {
            const double fixed = (total != 0.0 ? weight / total : weight) * kScale;
            span.weights.push_back(
                static_cast<std::int32_t>(fixed < 0.0 ? fixed - 0.5 : fixed + 0.5));
        }
    }
    return spans;
}

std::uint8_t apply(const std::uint8_t* source, std::size_t stride, const Span& span) {
    std::int64_t sum = kRounding;
    for (std::size_t index = 0; index < span.weights.size(); ++index)
        sum += static_cast<std::int64_t>(
                   source[(static_cast<std::size_t>(span.first) + index) * stride]) *
               span.weights[index];
    if (sum <= 0)
        return 0;
    return static_cast<std::uint8_t>(std::min<std::int64_t>(sum >> kPrecisionBits, 255));
}

std::vector<std::uint8_t> horizontal_pass(const std::uint8_t* rgb, std::int32_t height,
                                          std::int32_t width, std::int32_t output_width, bool cubic,
                                          double extent) {
    const auto spans = plan(width, output_width, cubic, extent);
    const auto rows = static_cast<std::size_t>(height);
    const auto columns = static_cast<std::size_t>(output_width);
    std::vector<std::uint8_t> output(rows * columns * 3);
    for (std::size_t y = 0; y < rows; ++y) {
        const auto* row = rgb + y * static_cast<std::size_t>(width) * 3;
        for (std::size_t x = 0; x < columns; ++x) {
            for (std::size_t c = 0; c < 3; ++c)
                output[(y * columns + x) * 3 + c] = apply(row + c, 3, spans[x]);
        }
    }
    return output;
}

std::vector<std::uint8_t> vertical_pass(const std::uint8_t* rgb, std::int32_t height,
                                        std::int32_t width, std::int32_t output_height, bool cubic,
                                        double extent) {
    const auto spans = plan(height, output_height, cubic, extent);
    const auto rows = static_cast<std::size_t>(output_height);
    const auto columns = static_cast<std::size_t>(width);
    std::vector<std::uint8_t> output(rows * columns * 3);
    for (std::size_t y = 0; y < rows; ++y) {
        for (std::size_t x = 0; x < columns; ++x) {
            for (std::size_t c = 0; c < 3; ++c)
                output[(y * columns + x) * 3 + c] = apply(rgb + x * 3 + c, columns * 3, spans[y]);
        }
    }
    return output;
}

std::size_t checked_pixels(std::uint32_t height, std::uint32_t width) {
    constexpr auto kLimit = static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max());
    if (height == 0 || width == 0 || height > kLimit || width > kLimit ||
        static_cast<std::uint64_t>(height) >
            std::numeric_limits<std::size_t>::max() / width / 4 / sizeof(float))
        throw std::invalid_argument("nougat image dimensions are empty or too large");
    const auto pixels = static_cast<std::size_t>(height) * width;
    if (pixels > 32U * 1024U * 1024U)
        throw std::invalid_argument("nougat image exceeds the preprocessing pixel limit");
    return pixels;
}

struct Page {
    std::vector<std::uint8_t> rgb;
    std::int32_t height;
    std::int32_t width;
};

Page crop_margin(const internal::ImageView& image) {
    const auto pixels = checked_pixels(image.height, image.width);
    const auto channels = static_cast<std::size_t>(image.channels);
    if (channels != 1 && channels != 3 && channels != 4)
        throw std::invalid_argument("nougat reads grayscale, RGB or RGBA images");
    const bool is_float = image.format == internal::ImageFormat::Float32;
    if (!is_float && image.format != internal::ImageFormat::UInt8)
        throw std::invalid_argument("nougat reads uint8 or float32 images");
    const auto element = is_float ? sizeof(float) : sizeof(std::uint8_t);
    if (image.data == nullptr || image.byte_size != pixels * channels * element)
        throw std::invalid_argument("nougat image data does not match its dimensions");

    const auto level = [&](std::size_t index) -> std::uint8_t {
        if (!is_float)
            return static_cast<const std::uint8_t*>(image.data)[index];
        const float value = static_cast<const float*>(image.data)[index];
        if (!std::isfinite(value) || value < 0.0F || value > 1.0F)
            throw std::invalid_argument("nougat float32 pixels must be finite and in [0, 1]");
        return static_cast<std::uint8_t>(static_cast<float>(static_cast<double>(value) * 255.0));
    };
    const auto rgb = [&](std::size_t index) {
        const auto start = index * channels;
        const auto first = level(start);
        if (channels == 1)
            return std::array{first, first, first};
        return std::array{first, level(start + 1), level(start + 2)};
    };
    const auto gray = [&](std::size_t index) {
        const auto [red, green, blue] = rgb(index);
        return (19595 * red + 38470 * green + 7471 * blue + 32768) >> 16;
    };
    // Scan the caller's view. Only the final crop needs an RGB buffer.
    int minimum = 255, maximum = 0;
    for (std::size_t i = 0; i < pixels; ++i) {
        const int luminance = gray(i);
        minimum = std::min(minimum, luminance);
        maximum = std::max(maximum, luminance);
    }
    const auto height = static_cast<std::int32_t>(image.height);
    const auto width = static_cast<std::int32_t>(image.width);
    std::int32_t top = 0, bottom = height, left = 0, right = width;
    if (minimum != maximum) {
        top = height;
        bottom = 0;
        left = width;
        right = 0;
        for (std::int32_t y = 0; y < height; ++y) {
            for (std::int32_t x = 0; x < width; ++x) {
                const auto luminance = gray(static_cast<std::size_t>(y) * width + x);
                if (255 * (luminance - minimum) < 200 * (maximum - minimum)) {
                    top = std::min(top, y);
                    bottom = std::max(bottom, y + 1);
                    left = std::min(left, x);
                    right = std::max(right, x + 1);
                }
            }
        }
    }

    Page cropped{{}, bottom - top, right - left};
    cropped.rgb.reserve(static_cast<std::size_t>(cropped.height) * cropped.width * 3);
    for (std::int32_t y = top; y < bottom; ++y) {
        for (std::int32_t x = left; x < right; ++x) {
            const auto pixel = rgb(static_cast<std::size_t>(y) * width + x);
            cropped.rgb.insert(cropped.rgb.end(), pixel.begin(), pixel.end());
        }
    }
    return cropped;
}

Page reduce_blocks(const Page& source, std::int32_t rows, std::int32_t columns) {
    Page result{{}, (source.height + rows - 1) / rows, (source.width + columns - 1) / columns};
    result.rgb.reserve(static_cast<std::size_t>(result.height) * result.width * 3);
    for (std::int32_t top = 0; top < source.height; top += rows) {
        const auto bottom = std::min(top + rows, source.height);
        for (std::int32_t left = 0; left < source.width; left += columns) {
            const auto right = std::min(left + columns, source.width);
            const auto count = static_cast<std::uint64_t>(bottom - top) * (right - left);
            std::array<std::uint64_t, 3> sum{};
            for (auto y = top; y < bottom; ++y) {
                for (auto x = left; x < right; ++x) {
                    const auto offset = (static_cast<std::size_t>(y) * source.width + x) * 3;
                    for (std::size_t c = 0; c < sum.size(); ++c)
                        sum[c] += source.rgb[offset + c];
                }
            }
            for (const auto channel : sum)
                result.rgb.push_back(reduce_channel(channel, count));
        }
    }
    return result;
}

void check_resize_work(std::int32_t height, std::int32_t width) {
    constexpr std::size_t max_resize_pixels = 8U * 1024U * 1024U;
    if (checked_pixels(height, width) > max_resize_pixels)
        throw std::invalid_argument("nougat image exceeds the resize work limit");
}

Page resize(Page source, std::int32_t height, std::int32_t width, bool cubic) {
    if (source.height == height && source.width == width)
        return source;
    check_resize_work(height, width);
    const auto reduce_y = cubic ? std::max(1, source.height / height / 2) : 1;
    const auto reduce_x = cubic ? std::max(1, source.width / width / 2) : 1;
    const double y_extent = static_cast<double>(source.height) / reduce_y;
    const double x_extent = static_cast<double>(source.width) / reduce_x;
    if (reduce_y > 1 || reduce_x > 1)
        source = reduce_blocks(source, reduce_y, reduce_x);
    std::vector<std::uint8_t> output;
    const auto rows_removed = static_cast<std::int64_t>(source.height) - height;
    const auto columns_removed = static_cast<std::int64_t>(source.width) - width;
    if (rows_removed > 0 && rows_removed > 2 * columns_removed) {
        check_resize_work(height, source.width);
        auto vertical =
            vertical_pass(source.rgb.data(), source.height, source.width, height, cubic, y_extent);
        output = horizontal_pass(vertical.data(), height, source.width, width, cubic, x_extent);
    } else {
        check_resize_work(source.height, width);
        auto horizontal =
            horizontal_pass(source.rgb.data(), source.height, source.width, width, cubic, x_extent);
        output = vertical_pass(horizontal.data(), source.height, width, height, cubic, y_extent);
    }
    return {std::move(output), height, width};
}

std::int32_t resized_edge(std::int32_t edge, std::int32_t new_short, std::int32_t old_short) {
    const auto output = static_cast<std::int64_t>(edge) * new_short / old_short;
    if (output <= 0 || output > std::numeric_limits<std::int32_t>::max())
        throw std::invalid_argument("nougat resize produces an unsupported image shape");
    return static_cast<std::int32_t>(output);
}

} // namespace

std::vector<float> preprocess(const internal::ImageView& image, const PreprocessConfig& config) {
    const auto plane = checked_pixels(config.height, config.width);
    if (!std::isfinite(config.rescale_factor) || config.rescale_factor <= 0.0 ||
        !std::all_of(config.image_mean.begin(), config.image_mean.end(),
                     [](float mean) { return std::isfinite(mean); }) ||
        !std::all_of(config.image_std.begin(), config.image_std.end(),
                     [](float std) { return std::isfinite(std) && std > 0.0F; }))
        throw std::invalid_argument("nougat preprocessing needs finite channel normalization");
    const auto bright = static_cast<float>(255.0 * config.rescale_factor);
    std::array<float, 3> normalized_dark;
    for (std::size_t c = 0; c < normalized_dark.size(); ++c) {
        normalized_dark[c] = -config.image_mean[c] / config.image_std[c];
        const auto normalized_bright = (bright - config.image_mean[c]) / config.image_std[c];
        if (!std::isfinite(normalized_dark[c]) || !std::isfinite(normalized_bright))
            throw std::invalid_argument("nougat preprocessing needs finite channel normalization");
    }
    auto page = crop_margin(image);
    const auto shortest_edge = std::min(config.height, config.width);
    const auto old_shortest = std::min(page.height, page.width);
    auto height = resized_edge(page.height, shortest_edge, old_shortest);
    auto width = resized_edge(page.width, shortest_edge, old_shortest);
    page = resize(std::move(page), height, width, false);

    if (height > config.height || width > config.width) {
        if (height > width) {
            width = resized_edge(width, config.height, height);
            height = config.height;
        } else {
            height = resized_edge(height, config.width, width);
            width = config.width;
        }
        page = resize(std::move(page), height, width, true);
    }

    std::vector<float> pixels(3 * plane);
    const auto pad_y = (config.height - height) / 2;
    const auto pad_x = (config.width - width) / 2;
    for (std::size_t c = 0; c < 3; ++c) {
        auto* channel = pixels.data() + c * plane;
        std::fill_n(channel, plane, normalized_dark[c]);
        for (std::int32_t y = 0; y < height; ++y) {
            for (std::int32_t x = 0; x < width; ++x) {
                const auto source = (static_cast<std::size_t>(y) * width + x) * 3 + c;
                const auto index = static_cast<std::size_t>(y + pad_y) * config.width + x + pad_x;
                const auto scaled = static_cast<float>(page.rgb[source] * config.rescale_factor);
                channel[index] = (scaled - config.image_mean[c]) / config.image_std[c];
            }
        }
    }
    return pixels;
}

} // namespace trtmc::nougat
