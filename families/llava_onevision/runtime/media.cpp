/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/llava_onevision/runtime/media.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace trtmc::llava_onevision {
namespace {

enum class Resampler { Pillow, Torchvision };

template <typename Weight>
struct FilterSpan {
    int first{0};
    std::vector<Weight> weights;
};

struct ResamplePlan {
    int precision{22};
    std::vector<FilterSpan<int32_t>> spans;
};

double cubic(double value) {
    constexpr double kA = -0.5;
    value = std::abs(value);
    if (value < 1.0)
        return ((kA + 2.0) * value - (kA + 3.0)) * value * value + 1.0;
    if (value < 2.0)
        return ((kA * value - 5.0 * kA) * value + 8.0 * kA) * value - 4.0 * kA;
    return 0.0;
}

std::vector<FilterSpan<double>> make_resize_taps(int input_size, int output_size) {
    const double scale = static_cast<double>(input_size) / output_size;
    const double filter_scale = std::max(scale, 1.0);
    const double support = 2.0 * filter_scale;
    const double inverse_filter_scale = 1.0 / filter_scale;
    std::vector<FilterSpan<double>> taps(static_cast<size_t>(output_size));
    for (std::int32_t output_index = 0; output_index < output_size; ++output_index) {
        const double center = (static_cast<double>(output_index) + 0.5) * scale;
        const auto first =
            std::max<std::int32_t>(0, static_cast<std::int32_t>(center - support + 0.5));
        const auto end =
            std::min<std::int32_t>(input_size, static_cast<std::int32_t>(center + support + 0.5));
        if (end <= first)
            throw std::runtime_error("LLaVA-OneVision bicubic resize produced empty support");

        auto& span = taps[output_index];
        span.first = first;
        auto& weights = span.weights;
        weights.reserve(size_t(end - first));
        double total = 0.0;
        for (std::int32_t index = first; index < end; ++index) {
            const double weight =
                cubic((static_cast<double>(index) - center + 0.5) * inverse_filter_scale);
            weights.push_back(weight);
            total += weight;
        }
        if (!std::isfinite(total) || total == 0.0)
            throw std::runtime_error("LLaVA-OneVision bicubic resize has invalid coefficients");
        for (double& weight : weights)
            weight /= total;
    }
    return taps;
}

ResamplePlan make_resize_plan(int input_size, int output_size, Resampler resampler) {
    const auto taps = make_resize_taps(input_size, output_size);
    ResamplePlan plan;
    if (resampler == Resampler::Torchvision) {
        // PyTorch picks a single signed-16-bit coefficient precision per axis.
        double largest = 0.0;
        for (const auto& span : taps)
            for (const double weight : span.weights)
                largest = std::max(largest, std::abs(weight));
        plan.precision = 0;
        while (plan.precision < 22 &&
               0.5 + largest * double(int64_t{1} << (plan.precision + 1)) < double(1 << 15))
            ++plan.precision;
    }
    const auto quantization_scale = double(int64_t{1} << plan.precision);
    plan.spans.reserve(taps.size());
    for (const auto& row : taps) {
        FilterSpan<int32_t> span{row.first, {}};
        span.weights.reserve(row.weights.size());
        for (const double weight : row.weights)
            span.weights.push_back(int32_t(std::lround(weight * quantization_scale)));
        plan.spans.push_back(std::move(span));
    }
    return plan;
}

uint8_t quantize_resize_sum(int64_t sum, int precision) {
    if (sum <= 0)
        return 0;
    return uint8_t(std::min<int64_t>(sum >> precision, 255));
}

uint8_t apply_resize_span(const uint8_t* source, int stride, const FilterSpan<int32_t>& span,
                          int precision) {
    int64_t sum = int64_t{1} << (precision - 1);
    for (size_t index = 0; index < span.weights.size(); ++index)
        sum += int64_t(source[(span.first + int(index)) * stride]) * span.weights[index];
    return quantize_resize_sum(sum, precision);
}

using Rgb = std::vector<std::uint8_t>;

float checked_component(const internal::ImageView& view, size_t index) {
    const auto* bytes = static_cast<const uint8_t*>(view.data);
    if (view.format == internal::ImageFormat::UInt8)
        return float(bytes[index]) / 255.0F;
    float value;
    std::memcpy(&value, bytes + index * sizeof(value), sizeof(value));
    if (!std::isfinite(value) || value < 0 || value > 1)
        throw std::invalid_argument("LLaVA-OneVision float image must be finite and in [0, 1]");
    return value;
}

size_t validate_image(const internal::ImageView& view) {
    constexpr auto max_extent = 8192U;
    const auto channels = view.channels;
    if (view.data == nullptr || !view.height || !view.width || view.height > max_extent ||
        view.width > max_extent || (channels != 1 && channels != 3 && channels != 4))
        throw std::invalid_argument("Invalid LLaVA-OneVision image dimensions or channels");
    const auto pixels = size_t(view.height) * view.width;
    if (view.format != internal::ImageFormat::UInt8 &&
        view.format != internal::ImageFormat::Float32)
        throw std::invalid_argument("Invalid LLaVA-OneVision image format");
    const bool floats = view.format == internal::ImageFormat::Float32;
    if (view.byte_size != pixels * channels * (floats ? sizeof(float) : 1))
        throw std::invalid_argument("Invalid LLaVA-OneVision image byte size");
    return pixels;
}

Rgb rgb8(const internal::ImageView& view) {
    const auto pixels = validate_image(view);
    const auto channels = view.channels;
    const auto* bytes = static_cast<const uint8_t*>(view.data);
    const bool floats = view.format == internal::ImageFormat::Float32;
    Rgb output(pixels * 3);
    for (size_t i = 0; i < pixels; ++i) {
        if (floats && channels == 4)
            static_cast<void>(checked_component(view, i * 4 + 3));
        for (unsigned c = 0; c < 3; ++c) {
            const size_t index = i * channels + (channels == 1 ? 0 : c);
            if (floats) {
                output[i * 3 + c] = uint8_t(std::lround(checked_component(view, index) * 255.0F));
            } else {
                output[i * 3 + c] = bytes[index];
            }
        }
    }
    return output;
}

Rgb resize_axis(const Rgb& source, Size from, Size to, bool horizontal, Resampler resampler) {
    const auto plan = horizontal ? make_resize_plan(from.width, to.width, resampler)
                                 : make_resize_plan(from.height, to.height, resampler);
    const int stride = horizontal ? 3 : from.width * 3;
    Rgb output(size_t(to.height) * to.width * 3);
    for (int y = 0; y < to.height; ++y) {
        for (int x = 0; x < to.width; ++x) {
            const size_t input_start = horizontal ? size_t(y) * from.width * 3 : size_t(x) * 3;
            const size_t output_start = (size_t(y) * to.width + x) * 3;
            const auto& span = plan.spans[horizontal ? x : y];
            for (int channel = 0; channel < 3; ++channel)
                output[output_start + channel] = apply_resize_span(
                    source.data() + input_start + channel, stride, span, plan.precision);
        }
    }
    return output;
}

Rgb resize(const Rgb& source, Size from, Size to, Resampler resampler = Resampler::Pillow) {
    if (from == to)
        return source;
    if (from.width == to.width)
        return resize_axis(source, from, to, false, resampler);
    if (from.height == to.height)
        return resize_axis(source, from, to, true, resampler);
    const int height_reduction = from.height - to.height;
    const int width_reduction = from.width - to.width;
    // Each pass rounds to bytes. Pillow performs the vertical pass first
    // when it reduces the input far more than the horizontal pass.
    if (resampler == Resampler::Pillow && height_reduction > 0 &&
        height_reduction > 2 * width_reduction) {
        const Size intermediate{to.height, from.width};
        return resize_axis(resize_axis(source, from, intermediate, false, resampler), intermediate,
                           to, true, resampler);
    }
    const Size intermediate{from.height, to.width};
    return resize_axis(resize_axis(source, from, intermediate, true, resampler), intermediate, to,
                       false, resampler);
}

Rgb resize_padded_axis(const Rgb& source, Size from, int side, int extent, bool horizontal) {
    constexpr uint8_t background = 127;
    const int source_extent = horizontal ? from.width : from.height;
    const int offset = (side - source_extent) / 2;
    const int stride = horizontal ? 3 : from.width * 3;
    const Size to = horizontal ? Size{from.height, extent} : Size{extent, from.width};
    const auto plan = make_resize_plan(side, extent, Resampler::Pillow);
    Rgb output(size_t(to.height) * to.width * 3);
    for (int pos = 0; pos < extent; ++pos) {
        const auto& span = plan.spans[pos];
        const int first = std::max(span.first, offset);
        const int end = std::min(span.first + int(span.weights.size()), offset + source_extent);
        int64_t pad_sum = int64_t{1} << (plan.precision - 1);
        for (auto weight : span.weights)
            pad_sum += int64_t(background) * weight;
        const int other_extent = horizontal ? from.height : from.width;
        for (int other = 0; other < other_extent; ++other) {
            const size_t input_start =
                horizontal ? size_t(other) * from.width * 3 : size_t(other) * 3;
            const size_t output_start =
                (horizontal ? size_t(other) * to.width + pos : size_t(pos) * to.width + other) * 3;
            for (int c = 0; c < 3; ++c) {
                int64_t sum = pad_sum;
                for (int j = first; j < end; ++j) {
                    const int pixel = source[input_start + size_t(j - offset) * stride + c];
                    sum += int64_t(pixel - background) * span.weights[j - span.first];
                }
                output[output_start + c] = quantize_resize_sum(sum, plan.precision);
            }
        }
    }
    return output;
}

std::vector<float> resize_float_axis(const std::vector<float>& source, Size from, int extent,
                                     bool horizontal) {
    const int source_extent = horizontal ? from.width : from.height;
    if (source_extent == extent)
        return source;
    const Size to = horizontal ? Size{from.height, extent} : Size{extent, from.width};
    const auto plan = make_resize_taps(source_extent, extent);
    const int stride = horizontal ? 3 : from.width * 3;
    std::vector<float> output(size_t(to.height) * to.width * 3);
    for (int y = 0; y < to.height; ++y)
        for (int x = 0; x < to.width; ++x) {
            const auto& span = plan[horizontal ? x : y];
            const size_t input_start = horizontal ? size_t(y) * from.width * 3 : size_t(x) * 3;
            const size_t output_start = (size_t(y) * to.width + x) * 3;
            for (int c = 0; c < 3; ++c) {
                double sum = 0;
                for (size_t j = 0; j < span.weights.size(); ++j)
                    sum += double(source[input_start + (span.first + j) * stride + c]) *
                           span.weights[j];
                output[output_start + c] = float(sum);
            }
        }
    return output;
}

std::vector<float> resize_video_float(const internal::ImageView& frame, int tile) {
    const size_t count = size_t(frame.height) * frame.width;
    std::vector<float> rgb(count * 3);
    for (size_t i = 0; i < count; ++i) {
        const float alpha = frame.channels == 4 ? checked_component(frame, 4 * i + 3) : 1.0F;
        for (int c = 0; c < 3; ++c) {
            const size_t component = i * frame.channels + (frame.channels == 1 ? 0 : c);
            rgb[i * 3 + c] = (1.0F - alpha) + alpha * checked_component(frame, component);
        }
    }
    auto horizontal = resize_float_axis(rgb, {int(frame.height), int(frame.width)}, tile, true);
    auto resized = resize_float_axis(horizontal, {int(frame.height), tile}, tile, false);
    std::vector<float> normalized;
    normalized.reserve(size_t(tile) * tile * 3);
    for (int c = 0; c < 3; ++c)
        for (size_t p = 0; p < size_t(tile) * tile; ++p)
            normalized.push_back(resized[p * 3 + c] * 2.0F - 1.0F);
    return normalized;
}

constexpr std::array<float, 3> kImageMean{0.5F, 0.5F, 0.5F};
constexpr std::array<float, 3> kImageStd{0.5F, 0.5F, 0.5F};

void append_tile(std::vector<float>& dst, const Rgb& source, int stride, int tile,
                 const std::array<float, 3>& mean, const std::array<float, 3>& std, int y0 = 0,
                 int x0 = 0) {
    for (int c = 0; c < 3; ++c)
        for (int y = 0; y < tile; ++y)
            for (int x = 0; x < tile; ++x) {
                const auto value = source[(size_t(y + y0) * stride + x + x0) * 3 + c];
                dst.push_back((static_cast<float>(double(value) / 255.0) - mean[c]) / std[c]);
            }
}

struct AxisSample {
    int first;
    int second;
    float weight;
};

AxisSample sample(int index, int from, int to) {
    const double coordinate = std::max(0.0, (double(index) + 0.5) * double(from) / to - 0.5);
    const int first = std::min(int(coordinate), from - 1);
    return {first, std::min(first + 1, from - 1), float(coordinate - first)};
}

float blend(float left, float right, float weight) {
    return float(double(left) + (double(right) - left) * weight);
}

template <typename Row>
void append_resized_row(std::vector<float>& out, Row row, AxisSample y, AxisSample x, int width) {
    const auto* a = row(y.first, x.first);
    const auto* b = row(y.first, x.second);
    const auto* c = row(y.second, x.first);
    const auto* d = row(y.second, x.second);
    for (int channel = 0; channel < width; ++channel)
        out.push_back(blend(blend(a[channel], b[channel], x.weight),
                            blend(c[channel], d[channel], x.weight), y.weight));
}

} // namespace

int ImageLayout::tiles() const {
    return 1 + tile_grid.height * tile_grid.width;
}

int ImageLayout::tokens() const {
    return patch_side * patch_side + (tiles() == 1 ? 1 : output.height * (output.width + 1));
}

ImageLayout layout_image(Size original, Span<const Size> grids, int tile, int patch_side) {
    if (original.height < 1 || original.width < 1 || original.height > 8192 ||
        original.width > 8192 || tile < 1 || tile > 512 || patch_side < 1 || patch_side > 32)
        throw std::invalid_argument("Invalid LLaVA-OneVision image size or tile geometry");
    ImageLayout result;
    result.patch_side = patch_side;
    // The processor uses only a square-padded base view for multi-image prompts.
    if (grids.empty()) {
        result.fit = original;
        result.canvas = {std::max(original.height, original.width),
                         std::max(original.height, original.width)};
        return result;
    }
    int best_effective = -1;
    int best_waste = std::numeric_limits<int>::max();
    for (const auto grid : grids) {
        if (grid.height < tile || grid.width < tile || grid.height > 6 * tile ||
            grid.width > 6 * tile || grid.height % tile || grid.width % tile)
            throw std::invalid_argument("Invalid LLaVA-OneVision grid resolution");
        const double scale =
            std::min(double(grid.height) / original.height, double(grid.width) / original.width);
        const int effective = std::min(original.height * original.width,
                                       int(original.height * scale) * int(original.width * scale));
        const int waste = grid.height * grid.width - effective;
        if (effective > best_effective || (effective == best_effective && waste < best_waste)) {
            best_effective = effective;
            best_waste = waste;
            result.canvas = grid;
        }
    }
    const auto canvas = result.canvas;
    const bool width_limited =
        int64_t(canvas.width) * original.height < int64_t(canvas.height) * original.width;
    // Transformers computes the fit with a double scale before taking the
    // ceiling. A mathematically integral product can round above the integer.
    const double fit_scale = width_limited ? double(canvas.width) / original.width
                                           : double(canvas.height) / original.height;
    result.fit = width_limited
                     ? Size{std::min(int(std::ceil(original.height * fit_scale)), canvas.height),
                            canvas.width}
                     : Size{canvas.height,
                            std::min(int(std::ceil(original.width * fit_scale)), canvas.width)};
    result.tile_grid = {canvas.height / tile, canvas.width / tile};
    result.unpadded = {result.tile_grid.height * patch_side, result.tile_grid.width * patch_side};
    auto& [height, width] = result.unpadded;
    if (width_limited) {
        const auto projected = int64_t(original.height) * width / original.width;
        result.top = int((height - projected) / 2);
        height -= 2 * result.top;
    } else {
        const auto projected = int64_t(original.width) * height / original.height;
        result.left = int((width - projected) / 2);
        width -= 2 * result.left;
    }
    if (height == 0 || width == 0)
        throw std::invalid_argument("LLaVA-OneVision image aspect ratio leaves no patch features");
    result.output = result.unpadded;
    const double ratio = std::sqrt(double(height * width) / double(9 * patch_side * patch_side));
    if (ratio > 1.1) {
        // Python floor division uses the remainder before rounding the
        // recovered integer quotient. Direct division can round up first.
        const auto floor_division = [ratio](int extent) {
            const double remainder = std::fmod(double(extent), ratio);
            return int(std::round((extent - remainder) / ratio));
        };
        result.output = {floor_division(height), floor_division(width)};
    }
    return result;
}

std::vector<float> image_pixels(const internal::ImageView& view, int tile,
                                const ImageLayout& layout) {
    const auto rgb = rgb8(view);
    const Size original{int(view.height), int(view.width)};
    std::vector<float> output;
    output.reserve(size_t(layout.tiles()) * 3 * tile * tile);
    if (layout.tiles() == 1) {
        // The square's width and height decrease equally, so Pillow uses width
        // first. Apply the same byte rounding after each virtual padding pass.
        const int side = layout.canvas.height;
        const auto horizontal = resize_padded_axis(rgb, original, side, tile, true);
        const auto resized =
            resize_padded_axis(horizontal, {original.height, tile}, side, tile, false);
        append_tile(output, resized, tile, tile, kImageMean, kImageStd);
        return output;
    }
    append_tile(output, resize(rgb, original, {tile, tile}), tile, tile, kImageMean, kImageStd);
    const auto fit = resize(rgb, original, layout.fit);
    Rgb canvas(size_t(layout.canvas.height) * layout.canvas.width * 3);
    const int top = (layout.canvas.height - layout.fit.height) / 2;
    const int left = (layout.canvas.width - layout.fit.width) / 2;
    for (int y = 0; y < layout.fit.height; ++y)
        std::copy_n(fit.data() + size_t(y) * layout.fit.width * 3, layout.fit.width * 3,
                    canvas.data() + (size_t(y + top) * layout.canvas.width + left) * 3);
    for (int y = 0; y < layout.tile_grid.height; ++y)
        for (int x = 0; x < layout.tile_grid.width; ++x)
            append_tile(output, canvas, layout.canvas.width, tile, kImageMean, kImageStd, y * tile,
                        x * tile);
    return output;
}

bool video_uses_float_resize(Span<const internal::ImageView> frames) {
    bool transparent = false;
    for (const auto& frame : frames) {
        const auto pixels = validate_image(frame);
        if (frame.channels == 4)
            for (size_t i = 0; i < pixels; ++i)
                transparent |= checked_component(frame, 4 * i + 3) < 1.0F;
    }
    return transparent;
}

std::vector<float> video_pixels(const internal::ImageView& frame, int tile, bool float_resize) {
    if (float_resize) {
        validate_image(frame);
        return resize_video_float(frame, tile);
    }
    const auto rgb = rgb8(frame);
    std::vector<float> pixels;
    pixels.reserve(size_t(tile) * tile * 3);
    append_tile(
        pixels,
        resize(rgb, {int(frame.height), int(frame.width)}, {tile, tile}, Resampler::Torchvision),
        tile, tile, kImageMean, kImageStd);
    return pixels;
}

std::vector<float> pack_image(Span<const float> features, Span<const float> newline,
                              const ImageLayout& layout) {
    const int side = layout.patch_side;
    const size_t width = newline.size();
    const size_t tile_values = size_t(side) * side * width;
    if (!width || features.size() != size_t(layout.tiles()) * tile_values)
        throw std::invalid_argument("LLaVA-OneVision image features do not match the tile layout");
    std::vector<float> output;
    output.reserve(size_t(layout.tokens()) * width);
    output.insert(output.end(), features.begin(), features.begin() + tile_values);
    if (layout.tiles() == 1) {
        output.insert(output.end(), newline.begin(), newline.end());
        return output;
    }
    const auto row = [&](int y, int x) {
        y += layout.top;
        x += layout.left;
        const int tile = 1 + (y / side) * layout.tile_grid.width + x / side;
        return features.data() + tile * tile_values + size_t((y % side) * side + x % side) * width;
    };
    for (int y = 0; y < layout.output.height; ++y) {
        for (int x = 0; x < layout.output.width; ++x)
            append_resized_row(output, row, sample(y, layout.unpadded.height, layout.output.height),
                               sample(x, layout.unpadded.width, layout.output.width), int(width));
        output.insert(output.end(), newline.begin(), newline.end());
    }
    return output;
}

std::vector<float> pool_frame(Span<const float> features, int patch_side, int width) {
    if (patch_side < 1 || patch_side > 32 || width < 1 || width > 4096 ||
        features.size() != size_t(patch_side) * patch_side * width)
        throw std::invalid_argument("LLaVA-OneVision video features have invalid frame shape");
    const int side = (patch_side + 1) / 2;
    std::vector<float> output;
    output.reserve(size_t(side) * side * width);
    const auto row = [&](int y, int x) {
        return features.data() + size_t(y * patch_side + x) * width;
    };
    for (int y = 0; y < side; ++y)
        for (int x = 0; x < side; ++x)
            append_resized_row(output, row, sample(y, patch_side, side),
                               sample(x, patch_side, side), width);
    return output;
}

} // namespace trtmc::llava_onevision
