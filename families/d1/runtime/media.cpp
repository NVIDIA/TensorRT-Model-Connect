/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/d1/runtime/media.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <tuple>

namespace trtmc::d1 {
namespace {

constexpr std::int32_t kChannels = 3;

// ---- Pillow 13 Resample.c, 8 bits per channel, BICUBIC (a = -0.5, support 2) -----------------

constexpr std::int32_t kPillowPrecision = 32 - 8 - 2;

double pillow_cubic(double x) {
    constexpr double a = -0.5;
    if (x < 0.0)
        x = -x;
    if (x < 1.0)
        return ((a + 2.0) * x - (a + 3.0)) * x * x + 1;
    if (x < 2.0)
        return (((x - 5) * x + 8) * x - 4) * a;
    return 0.0;
}

struct PillowAxis {
    std::int32_t taps{0};
    std::vector<std::int32_t> first, count, weights;
};

// precompute_coeffs + normalize_coeffs_8bpc for the box (0, size), which Pillow holds as floats.
PillowAxis pillow_axis(std::int32_t in_size, std::int32_t out_size) {
    const double scale = static_cast<double>(static_cast<float>(in_size)) / out_size;
    const double filter_scale = std::max(scale, 1.0);
    const double support = 2.0 * filter_scale;
    PillowAxis axis;
    axis.taps = static_cast<std::int32_t>(std::ceil(support)) * 2 + 1;
    axis.first.resize(out_size);
    axis.count.resize(out_size);
    axis.weights.assign(static_cast<std::size_t>(out_size) * axis.taps, 0);
    std::vector<double> floating(axis.taps);
    for (std::int32_t out = 0; out < out_size; ++out) {
        const double center = (out + 0.5) * scale;
        const double inverse = 1.0 / filter_scale;
        const std::int32_t first = std::max(static_cast<std::int32_t>(center - support + 0.5), 0);
        const std::int32_t last =
            std::min(static_cast<std::int32_t>(center + support + 0.5), in_size);
        const std::int32_t count = std::clamp(last - first, 0, axis.taps);
        double total = 0.0;
        for (std::int32_t tap = 0; tap < count; ++tap) {
            floating[tap] = pillow_cubic((tap + first - center + 0.5) * inverse);
            total += floating[tap];
        }
        for (std::int32_t tap = 0; tap < count; ++tap) {
            const double weight = total != 0.0 ? floating[tap] / total : floating[tap];
            const double scaled = weight * (1 << kPillowPrecision);
            axis.weights[static_cast<std::size_t>(out) * axis.taps + tap] =
                static_cast<std::int32_t>(scaled < 0 ? -0.5 + scaled : 0.5 + scaled);
        }
        axis.first[out] = first;
        axis.count[out] = count;
    }
    return axis;
}

std::uint8_t pillow_sum(const std::uint8_t* source, std::size_t stride, const PillowAxis& axis,
                        std::int32_t out) {
    std::int64_t sum = std::int64_t{1} << (kPillowPrecision - 1);
    const auto* weights = axis.weights.data() + static_cast<std::size_t>(out) * axis.taps;
    const auto* start = source + static_cast<std::size_t>(axis.first[out]) * stride;
    for (std::int32_t tap = 0; tap < axis.count[out]; ++tap)
        sum += static_cast<std::int64_t>(start[tap * stride]) * weights[tap];
    return static_cast<std::uint8_t>(std::clamp<std::int64_t>(sum >> kPillowPrecision, 0, 255));
}

std::vector<std::uint8_t> pillow_horizontal(const std::vector<std::uint8_t>& image,
                                            std::int32_t height, std::int32_t width,
                                            std::int32_t out_width) {
    const auto axis = pillow_axis(width, out_width);
    std::vector<std::uint8_t> out(static_cast<std::size_t>(height) * out_width * kChannels);
    for (std::int32_t y = 0; y < height; ++y) {
        const auto* row = image.data() + static_cast<std::size_t>(y) * width * kChannels;
        for (std::int32_t x = 0; x < out_width; ++x)
            for (std::int32_t c = 0; c < kChannels; ++c)
                out[(static_cast<std::size_t>(y) * out_width + x) * kChannels + c] =
                    pillow_sum(row + c, kChannels, axis, x);
    }
    return out;
}

std::vector<std::uint8_t> pillow_vertical(const std::vector<std::uint8_t>& image,
                                          std::int32_t height, std::int32_t width,
                                          std::int32_t out_height) {
    const auto axis = pillow_axis(height, out_height);
    const auto stride = static_cast<std::size_t>(width) * kChannels;
    std::vector<std::uint8_t> out(static_cast<std::size_t>(out_height) * stride);
    for (std::int32_t y = 0; y < out_height; ++y)
        for (std::size_t column = 0; column < stride; ++column)
            out[y * stride + column] = pillow_sum(image.data() + column, stride, axis, y);
    return out;
}

// ---- PyTorch CPU uint8 antialias bicubic (torchvision resize of uint8 tensors) -------------

double keys_cubic(double x) {
    constexpr double a = -0.5;
    x = std::abs(x);
    if (x < 1.0)
        return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
    if (x < 2.0)
        return ((a * x - 5.0 * a) * x + 8.0 * a) * x - 4.0 * a;
    return 0.0;
}

struct TorchAxis {
    std::int32_t taps{0};
    std::uint32_t precision{0};
    std::vector<std::int32_t> first, count;
    std::vector<std::int16_t> weights;
};

// _compute_indices_min_size_weights_aa in double, then the int16 weights of the uint8 path at
// the largest precision that keeps the biggest weight below 2^15.
TorchAxis torch_axis(std::int32_t in_size, std::int32_t out_size) {
    const double scale = static_cast<double>(in_size) / out_size;
    const double support = scale >= 1.0 ? 2.0 * scale : 2.0;
    TorchAxis axis;
    axis.taps = static_cast<std::int32_t>(std::ceil(support)) * 2 + 1;
    axis.first.resize(out_size);
    axis.count.resize(out_size);
    std::vector<double> floating(static_cast<std::size_t>(out_size) * axis.taps, 0.0);
    double maximum = 0.0;
    for (std::int32_t out = 0; out < out_size; ++out) {
        const double center = scale * (out + 0.5);
        const double inverse = scale >= 1.0 ? 1.0 / scale : 1.0;
        const auto first =
            std::max(static_cast<std::int64_t>(center - support + 0.5), std::int64_t{0});
        const auto last = std::min(static_cast<std::int64_t>(center + support + 0.5),
                                   static_cast<std::int64_t>(in_size));
        const auto count = std::clamp<std::int64_t>(last - first, 0, axis.taps);
        double* row = floating.data() + static_cast<std::size_t>(out) * axis.taps;
        double total = 0.0;
        for (std::int64_t tap = 0; tap < count; ++tap) {
            row[tap] = keys_cubic((tap + first - center + 0.5) * inverse);
            total += row[tap];
        }
        if (total != 0.0) {
            for (std::int64_t tap = 0; tap < count; ++tap) {
                row[tap] /= total;
                maximum = std::max(maximum, row[tap]);
            }
        }
        axis.first[out] = static_cast<std::int32_t>(first);
        axis.count[out] = static_cast<std::int32_t>(count);
    }
    for (; axis.precision < 22; ++axis.precision) {
        const auto next = static_cast<std::int32_t>(
            0.5 + maximum * static_cast<double>(std::uint32_t{1} << (axis.precision + 1)));
        if (next >= (1 << 15))
            break;
    }
    const double multiplier = static_cast<double>(std::uint32_t{1} << axis.precision);
    axis.weights.resize(floating.size());
    for (std::size_t i = 0; i < floating.size(); ++i) {
        const double value = floating[i] * multiplier;
        axis.weights[i] =
            static_cast<std::int16_t>(value < 0.0 ? static_cast<std::int32_t>(value - 0.5)
                                                  : static_cast<std::int32_t>(value + 0.5));
    }
    return axis;
}

std::uint8_t torch_sum(const std::uint8_t* source, std::size_t stride, const TorchAxis& axis,
                       std::int32_t out) {
    std::int32_t sum = std::int32_t{1} << (axis.precision - 1);
    const auto* weights = axis.weights.data() + static_cast<std::size_t>(out) * axis.taps;
    const auto* start = source + static_cast<std::size_t>(axis.first[out]) * stride;
    for (std::int32_t tap = 0; tap < axis.count[out]; ++tap)
        sum += static_cast<std::int32_t>(start[tap * stride]) * weights[tap];
    return static_cast<std::uint8_t>(std::clamp(sum >> axis.precision, 0, 255));
}

// ---- LFM2-VL processor geometry -------------------------------------------------------------

// Python's round() of a float: halves go to the even neighbour, independent of the FPU mode.
std::int64_t round_half_even(double value) {
    const double low = std::floor(value);
    const double fraction = value - low;
    auto result = static_cast<std::int64_t>(low);
    if (fraction > 0.5 || (fraction == 0.5 && (result % 2 != 0)))
        ++result;
    return result;
}

std::int64_t round_by_factor(std::int64_t number, std::int64_t factor) {
    return round_half_even(static_cast<double>(number) / static_cast<double>(factor)) * factor;
}

struct Size {
    std::int32_t height, width;
};

Size smart_resize(std::int32_t height, std::int32_t width, const ImageSettings& s) {
    const std::int64_t factor = s.patch_size * s.downsample;
    const std::int64_t area =
        static_cast<std::int64_t>(s.patch_size) * s.patch_size * s.downsample * s.downsample;
    const std::int64_t min_pixels = s.min_image_tokens * area;
    const std::int64_t max_pixels = s.max_image_tokens * area;
    std::int64_t h = std::max(factor, round_by_factor(height, factor));
    std::int64_t w = std::max(factor, round_by_factor(width, factor));
    const double pixels = static_cast<double>(static_cast<std::int64_t>(height) * width);
    if (h * w > max_pixels) {
        const double beta = std::sqrt(pixels / static_cast<double>(max_pixels));
        h = std::max<std::int64_t>(
            factor, static_cast<std::int64_t>(std::floor(height / beta / factor)) * factor);
        w = std::max<std::int64_t>(
            factor, static_cast<std::int64_t>(std::floor(width / beta / factor)) * factor);
    } else if (h * w < min_pixels) {
        const double beta = std::sqrt(static_cast<double>(min_pixels) / pixels);
        h = static_cast<std::int64_t>(std::ceil(height * beta / factor)) * factor;
        w = static_cast<std::int64_t>(std::ceil(width * beta / factor)) * factor;
    }
    if (h > std::numeric_limits<std::int32_t>::max() ||
        w > std::numeric_limits<std::int32_t>::max())
        throw std::invalid_argument("image size out of range");
    return {static_cast<std::int32_t>(h), static_cast<std::int32_t>(w)};
}

bool too_large(std::int32_t height, std::int32_t width, const ImageSettings& s) {
    const std::int64_t factor = s.patch_size * s.downsample;
    const std::int64_t h = std::max<std::int64_t>(s.patch_size, round_by_factor(height, factor));
    const std::int64_t w = std::max<std::int64_t>(s.patch_size, round_by_factor(width, factor));
    const double limit =
        static_cast<double>(static_cast<std::int64_t>(s.max_image_tokens) * s.patch_size *
                            s.patch_size * s.downsample * s.downsample) *
        s.max_pixels_tolerance;
    return static_cast<double>(h * w) > limit;
}

std::pair<std::int32_t, std::int32_t> grid_layout(std::int32_t height, std::int32_t width,
                                                  const ImageSettings& s) {
    const double aspect = static_cast<double>(width) / height;
    const double area = static_cast<double>(static_cast<std::int64_t>(width) * height);
    double best_difference = std::numeric_limits<double>::infinity();
    std::pair<std::int32_t, std::int32_t> best{1, 1};
    for (const auto& grid : s.grids) {
        const double difference = std::abs(aspect - static_cast<double>(grid.first) / grid.second);
        if (difference < best_difference) {
            best_difference = difference;
            best = grid;
        } else if (difference == best_difference) {
            const double target =
                static_cast<double>(s.tile_size) * s.tile_size * grid.first * grid.second;
            if (area > 0.5 * target)
                best = grid;
        }
    }
    return best;
}

Crop make_crop(const std::uint8_t* image, std::size_t row_stride, std::int32_t height,
               std::int32_t width, std::int32_t patch) {
    Crop crop;
    crop.grid_height = height / patch;
    crop.grid_width = width / patch;
    const std::size_t patch_values = static_cast<std::size_t>(patch) * patch * kChannels;
    crop.patches.resize(static_cast<std::size_t>(crop.grid_height) * crop.grid_width *
                        patch_values);
    float* out = crop.patches.data();
    for (std::int32_t py = 0; py < crop.grid_height; ++py)
        for (std::int32_t px = 0; px < crop.grid_width; ++px)
            for (std::int32_t y = 0; y < patch; ++y)
                for (std::int32_t x = 0; x < patch; ++x)
                    for (std::int32_t c = 0; c < kChannels; ++c) {
                        const auto value =
                            image[static_cast<std::size_t>(py * patch + y) * row_stride +
                                  static_cast<std::size_t>(px * patch + x) * kChannels + c];
                        // torchvision's fused rescale and normalize: (x - 127.5) / 127.5 in
                        // float32.
                        *out++ = (static_cast<float>(value) - 127.5F) / 127.5F;
                    }
    return crop;
}

// The geometry of one image: its size after the cap, the processor's resized size, and its tiles.
struct Layout {
    std::int32_t height, width; // after the released runner's cap at cap_pixels
    Size resized;               // the single crop, or the thumbnail of a tiled image
    bool tiled;
    std::int32_t columns, rows;
    std::int32_t tokens_per_side; // of a tile
    std::int64_t resized_tokens;  // of the single crop or the thumbnail
};

Layout image_layout(std::int32_t height, std::int32_t width, const ImageSettings& s) {
    if (height <= 0 || width <= 0)
        throw std::invalid_argument("an image needs positive dimensions");
    Layout layout{height, width, {0, 0}, false, 1, 1, 0, 0};
    const std::int64_t pixels = static_cast<std::int64_t>(height) * width;
    if (pixels > s.cap_pixels) {
        const double scale =
            std::sqrt(static_cast<double>(s.cap_pixels) / static_cast<double>(pixels));
        layout.width = std::max<std::int32_t>(1, static_cast<std::int32_t>(width * scale));
        layout.height = std::max<std::int32_t>(1, static_cast<std::int32_t>(height * scale));
    }
    layout.resized = smart_resize(layout.height, layout.width, s);
    // Tiles are tile_size squares; the single crop or thumbnail has the smart-resized size.
    const std::int64_t tile_patches =
        static_cast<std::int64_t>(s.tile_size / s.patch_size) * (s.tile_size / s.patch_size);
    const std::int64_t resized_patches =
        static_cast<std::int64_t>(layout.resized.height / s.patch_size) *
        (layout.resized.width / s.patch_size);
    if (tile_patches > s.max_patches || resized_patches > s.max_patches)
        throw std::invalid_argument("an image crop of " + std::to_string(layout.resized.height) +
                                    " x " + std::to_string(layout.resized.width) +
                                    " pixels exceeds the vision tower's patch budget");
    layout.tokens_per_side = s.tile_size / s.patch_size / s.downsample;
    layout.resized_tokens =
        static_cast<std::int64_t>(layout.resized.height / s.patch_size / s.downsample) *
        (layout.resized.width / s.patch_size / s.downsample);
    layout.tiled = too_large(layout.height, layout.width, s);
    if (layout.tiled)
        std::tie(layout.columns, layout.rows) = grid_layout(layout.height, layout.width, s);
    return layout;
}

std::string repeat(const std::string& text, std::int64_t count) {
    std::string out;
    out.reserve(text.size() * static_cast<std::size_t>(count));
    for (std::int64_t i = 0; i < count; ++i)
        out += text;
    return out;
}

} // namespace

std::uint16_t to_bf16(float value) {
    std::uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    if (std::isnan(value))
        return static_cast<std::uint16_t>((bits >> 16) | 0x40U);
    bits += 0x7FFFU + ((bits >> 16) & 1U);
    return static_cast<std::uint16_t>(bits >> 16);
}

float from_bf16(std::uint16_t value) {
    const std::uint32_t bits = static_cast<std::uint32_t>(value) << 16;
    float result;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

std::vector<std::uint8_t> pillow_bicubic(const std::vector<std::uint8_t>& rgb, std::int32_t height,
                                         std::int32_t width, std::int32_t out_height,
                                         std::int32_t out_width) {
    if (height <= 0 || width <= 0 || out_height <= 0 || out_width <= 0 ||
        rgb.size() != static_cast<std::size_t>(height) * width * kChannels)
        throw std::invalid_argument("resize needs a non-empty RGB image");
    std::vector<std::uint8_t> image = rgb;
    // Pillow 13 resamples vertically first when the height shrinks by more than twice as many
    // pixels as the width; each pass rounds to 8 bits, so the order changes the result.
    const std::int64_t shrink_height = static_cast<std::int64_t>(height) - out_height;
    const std::int64_t shrink_width = static_cast<std::int64_t>(width) - out_width;
    const bool horizontal_first = !(shrink_height > 0 && shrink_height > shrink_width * 2);
    if (horizontal_first) {
        if (out_width != width)
            image = pillow_horizontal(image, height, width, out_width);
        if (out_height != height)
            image = pillow_vertical(image, height, out_width, out_height);
    } else {
        if (out_height != height)
            image = pillow_vertical(image, height, width, out_height);
        if (out_width != width)
            image = pillow_horizontal(image, out_height, width, out_width);
    }
    return image;
}

std::vector<std::uint8_t> torch_bicubic_aa(const std::vector<std::uint8_t>& rgb,
                                           std::int32_t height, std::int32_t width,
                                           std::int32_t out_height, std::int32_t out_width) {
    if (height <= 0 || width <= 0 || out_height <= 0 || out_width <= 0 ||
        rgb.size() != static_cast<std::size_t>(height) * width * kChannels)
        throw std::invalid_argument("resize needs a non-empty RGB image");
    std::vector<std::uint8_t> image = rgb;
    if (out_width != width) { // PyTorch's uint8 path: horizontal pass first
        const auto axis = torch_axis(width, out_width);
        std::vector<std::uint8_t> out(static_cast<std::size_t>(height) * out_width * kChannels);
        for (std::int32_t y = 0; y < height; ++y)
            for (std::int32_t x = 0; x < out_width; ++x)
                for (std::int32_t c = 0; c < kChannels; ++c)
                    out[(static_cast<std::size_t>(y) * out_width + x) * kChannels + c] = torch_sum(
                        image.data() + static_cast<std::size_t>(y) * width * kChannels + c,
                        kChannels, axis, x);
        image = std::move(out);
    }
    if (out_height != height) {
        const auto axis = torch_axis(height, out_height);
        const auto stride = static_cast<std::size_t>(out_width) * kChannels;
        std::vector<std::uint8_t> out(static_cast<std::size_t>(out_height) * stride);
        for (std::int32_t y = 0; y < out_height; ++y)
            for (std::size_t column = 0; column < stride; ++column)
                out[y * stride + column] = torch_sum(image.data() + column, stride, axis, y);
        image = std::move(out);
    }
    return image;
}

PreparedImage prepare_image(const std::vector<std::uint8_t>& rgb, std::int32_t height,
                            std::int32_t width, const ImageSettings& s) {
    if (height <= 0 || width <= 0 ||
        rgb.size() != static_cast<std::size_t>(height) * width * kChannels)
        throw std::invalid_argument("an image needs contiguous RGB bytes and positive dimensions");
    // Every crop's geometry is checked before any resize or patch buffer.
    const auto layout = image_layout(height, width, s);
    std::vector<std::uint8_t> image = rgb;
    // The released runner caps every picture at cap_pixels before the processor.
    if (layout.height != height || layout.width != width) {
        image = pillow_bicubic(image, height, width, layout.height, layout.width);
        height = layout.height;
        width = layout.width;
    }
    const auto& resized = layout.resized;
    const auto per_side = layout.tokens_per_side;
    PreparedImage result;
    result.markup = "<|image_start|>";
    if (layout.tiled) {
        const std::int32_t big_height = s.tile_size * layout.rows;
        const std::int32_t big_width = s.tile_size * layout.columns;
        const auto big = torch_bicubic_aa(image, height, width, big_height, big_width);
        const auto stride = static_cast<std::size_t>(big_width) * kChannels;
        for (std::int32_t r = 0; r < layout.rows; ++r)
            for (std::int32_t c = 0; c < layout.columns; ++c) {
                const auto* origin = big.data() +
                                     static_cast<std::size_t>(r) * s.tile_size * stride +
                                     static_cast<std::size_t>(c) * s.tile_size * kChannels;
                result.crops.push_back(
                    make_crop(origin, stride, s.tile_size, s.tile_size, s.patch_size));
                result.markup += "<|img_row_" + std::to_string(r + 1) + "_col_" +
                                 std::to_string(c + 1) + "|>" +
                                 repeat("<image>", static_cast<std::int64_t>(per_side) * per_side);
            }
        // Grids have at least two tiles (checked at load), so a tiled image has a thumbnail.
        const auto thumbnail =
            torch_bicubic_aa(image, height, width, resized.height, resized.width);
        result.crops.push_back(make_crop(thumbnail.data(),
                                         static_cast<std::size_t>(resized.width) * kChannels,
                                         resized.height, resized.width, s.patch_size));
        result.markup += "<|img_thumbnail|>" + repeat("<image>", layout.resized_tokens);
    } else {
        const auto single = torch_bicubic_aa(image, height, width, resized.height, resized.width);
        result.crops.push_back(make_crop(single.data(),
                                         static_cast<std::size_t>(resized.width) * kChannels,
                                         resized.height, resized.width, s.patch_size));
        result.markup += repeat("<image>", layout.resized_tokens);
    }
    result.markup += "<|image_end|>";
    return result;
}

std::int64_t image_token_count(std::int32_t height, std::int32_t width, const ImageSettings& s) {
    const auto layout = image_layout(height, width, s);
    // <|image_start|>, the single crop's or the thumbnail's tokens, <|image_end|>
    std::int64_t tokens = 2 + layout.resized_tokens;
    if (layout.tiled) // a row/column marker per tile, the tiles' tokens, <|img_thumbnail|>
        tokens +=
            static_cast<std::int64_t>(layout.rows) * layout.columns *
                (1 + static_cast<std::int64_t>(layout.tokens_per_side) * layout.tokens_per_side) +
            1;
    return tokens;
}

std::vector<std::uint16_t> resample_positions(const std::vector<std::uint16_t>& table,
                                              std::int32_t side, std::int32_t dim,
                                              std::int32_t grid_height, std::int32_t grid_width) {
    if (side <= 0 || dim <= 0 || grid_height <= 0 || grid_width <= 0 ||
        table.size() != static_cast<std::size_t>(side) * side * dim)
        throw std::invalid_argument("invalid position table geometry");
    struct Axis {
        std::vector<std::int32_t> first, count;
        std::vector<std::uint16_t> weights; // BF16, `taps` per output
        std::int32_t taps;
    };
    // upsample_antialias::_compute_weights_span / _compute_weights with the bilinear filter,
    // float accumulation and BF16 weight storage, as the CUDA kernel computes them.
    auto make_axis = [](std::int32_t input, std::int32_t output) {
        const float scale = static_cast<float>(input) / static_cast<float>(output);
        const float support = scale >= 1.0F ? (2 * 0.5F) * scale : 2 * 0.5F;
        Axis axis;
        axis.taps = static_cast<std::int32_t>(std::ceil(support)) * 2 + 1;
        axis.first.resize(output);
        axis.count.resize(output);
        axis.weights.assign(static_cast<std::size_t>(output) * axis.taps, 0);
        const float inverse = scale >= 1.0F ? static_cast<float>(1.0 / scale) : 1.0F;
        for (std::int32_t i = 0; i < output; ++i) {
            const float center = scale * (static_cast<float>(i) + 0.5F);
            const std::int32_t first =
                std::max(static_cast<std::int32_t>(center - support + 0.5F), 0);
            const std::int32_t count =
                std::min(static_cast<std::int32_t>(center + support + 0.5F), input) - first;
            const float offset = static_cast<float>(first) - center;
            std::uint16_t* weights = axis.weights.data() + static_cast<std::size_t>(i) * axis.taps;
            float total = 0.0F;
            for (std::int32_t j = 0; j < count; ++j) {
                float x = (static_cast<float>(j) + offset + 0.5F) * inverse;
                x = x < 0 ? -x : x;
                const float w = x < 1.0F ? 1.0F - x : 0.0F;
                weights[j] = to_bf16(w);
                total += w;
            }
            for (std::int32_t j = 0; j < count; ++j)
                if (total != 0.0F)
                    weights[j] = to_bf16(from_bf16(weights[j]) / total);
            axis.first[i] = first;
            axis.count[i] = std::max(count, 0);
        }
        return axis;
    };
    const auto rows = make_axis(side, grid_height);
    const auto columns = make_axis(side, grid_width);
    std::vector<std::uint16_t> out(static_cast<std::size_t>(grid_height) * grid_width * dim);
    std::vector<std::uint16_t> buffer(rows.taps);
    for (std::int32_t oy = 0; oy < grid_height; ++oy)
        for (std::int32_t ox = 0; ox < grid_width; ++ox) {
            const auto* wx = columns.weights.data() + static_cast<std::size_t>(ox) * columns.taps;
            const auto* wy = rows.weights.data() + static_cast<std::size_t>(oy) * rows.taps;
            for (std::int32_t c = 0; c < dim; ++c) {
                for (std::int32_t y = 0; y < rows.count[oy]; ++y) {
                    const std::int32_t sy = rows.first[oy] + y;
                    const auto at = [&](std::int32_t sx) {
                        return from_bf16(
                            table[(static_cast<std::size_t>(sy) * side + sx) * dim + c]);
                    };
                    float sum = at(columns.first[ox]) * from_bf16(wx[0]);
                    for (std::int32_t x = 1; x < columns.count[ox]; ++x)
                        sum = std::fma(at(columns.first[ox] + x), from_bf16(wx[x]), sum);
                    buffer[y] = to_bf16(sum);
                }
                float sum = from_bf16(buffer[0]) * from_bf16(wy[0]);
                for (std::int32_t y = 1; y < rows.count[oy]; ++y)
                    sum = std::fma(from_bf16(buffer[y]), from_bf16(wy[y]), sum);
                out[(static_cast<std::size_t>(oy) * grid_width + ox) * dim + c] = to_bf16(sum);
            }
        }
    return out;
}

std::vector<std::int32_t> unshuffle_order(std::int32_t grid_height, std::int32_t grid_width) {
    if (grid_height <= 0 || grid_width <= 0 || grid_height % 2 || grid_width % 2)
        throw std::invalid_argument("pixel unshuffle needs an even patch grid");
    std::vector<std::int32_t> order;
    order.reserve(static_cast<std::size_t>(grid_height) * grid_width);
    for (std::int32_t i = 0; i < grid_height / 2; ++i)
        for (std::int32_t j = 0; j < grid_width / 2; ++j)
            for (const auto& [dy, dx] :
                 {std::pair{0, 0}, std::pair{0, 1}, std::pair{1, 0}, std::pair{1, 1}})
                order.push_back((2 * i + dy) * grid_width + 2 * j + dx);
    return order;
}

} // namespace trtmc::d1
