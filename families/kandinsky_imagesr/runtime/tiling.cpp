/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/kandinsky_imagesr/runtime/tiling.h"

#include "families/kandinsky_imagesr/runtime/config.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace trtmc::kandinsky_imagesr {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kBicubicA = -0.75;
constexpr std::int32_t kChannels = 3;

struct CubicTap {
    std::array<std::int32_t, 4> idx;
    std::array<double, 4> w;
};

std::vector<CubicTap> build_bicubic_taps(std::int32_t in_size, std::int32_t out_size) {
    std::vector<CubicTap> taps(static_cast<std::size_t>(out_size));
    const double scale = static_cast<double>(in_size) / static_cast<double>(out_size);
    for (std::int32_t out_i = 0; out_i < out_size; ++out_i) {
        const double real_x = scale * (static_cast<double>(out_i) + 0.5) - 0.5;
        const std::int32_t base = static_cast<std::int32_t>(std::floor(real_x));
        const double t = real_x - static_cast<double>(base);
        const double tp1 = t + 1.0;
        const double omt = 1.0 - t;

        const double w0 =
            ((kBicubicA * tp1 - 5.0 * kBicubicA) * tp1 + 8.0 * kBicubicA) * tp1 - 4.0 * kBicubicA;
        const double w1 = ((kBicubicA + 2.0) * t - (kBicubicA + 3.0)) * t * t + 1.0;
        const double w2 = ((kBicubicA + 2.0) * omt - (kBicubicA + 3.0)) * omt * omt + 1.0;
        const double w3 = 1.0 - w0 - w1 - w2;

        auto clamp_idx = [in_size](std::int32_t i) -> std::int32_t {
            return std::clamp(i, static_cast<std::int32_t>(0), in_size - 1);
        };
        taps[static_cast<std::size_t>(out_i)] = {
            {clamp_idx(base - 1), clamp_idx(base), clamp_idx(base + 1), clamp_idx(base + 2)},
            {w0, w1, w2, w3},
        };
    }
    return taps;
}

void validate_image_view(const internal::ImageView& image) {
    if (image.data == nullptr || image.channels != static_cast<std::uint32_t>(kChannels))
        throw std::invalid_argument("kandinsky_imagesr requires contiguous 3-channel RGB input");
    if (image.height == 0 || image.width == 0 || image.height > kMaxInputDim ||
        image.width > kMaxInputDim) {
        throw std::invalid_argument("kandinsky_imagesr input dimensions out of supported range");
    }
    if (image.format != internal::ImageFormat::UInt8 &&
        image.format != internal::ImageFormat::Float32) {
        throw std::invalid_argument("kandinsky_imagesr supports UInt8 and Float32 RGB inputs");
    }
    const std::size_t elem_size =
        image.format == internal::ImageFormat::UInt8 ? sizeof(std::uint8_t) : sizeof(float);
    const std::size_t expected_bytes = static_cast<std::size_t>(image.height) *
                                       static_cast<std::size_t>(image.width) *
                                       static_cast<std::size_t>(kChannels) * elem_size;
    if (image.byte_size != expected_bytes)
        throw std::invalid_argument("kandinsky_imagesr input byte_size does not match shape");
}

std::vector<double> periodic_hann_1d(std::int32_t len, bool start_edge, bool end_edge) {
    std::vector<double> w(static_cast<std::size_t>(len));
    const double inv_len = 1.0 / static_cast<double>(len);
    for (std::int32_t i = 0; i < len; ++i)
        w[static_cast<std::size_t>(i)] =
            0.5 - 0.5 * std::cos(2.0 * kPi * static_cast<double>(i) * inv_len);
    const std::int32_t half = len / 2;
    if (start_edge)
        std::fill(w.begin(), w.begin() + half, 1.0);
    if (end_edge)
        std::fill(w.begin() + half, w.end(), 1.0);
    return w;
}

} // namespace

TilePlan plan_tiling(const internal::ImageView& image, std::int32_t lq_tile,
                     std::int32_t upscale_factor, double overlap) {
    validate_image_view(image);
    if (lq_tile <= 0 || upscale_factor <= 0)
        throw std::invalid_argument("plan_tiling requires positive tile size and upscale_factor");
    if (!std::isfinite(overlap) || !(overlap >= 0.0 && overlap < 1.0))
        throw std::invalid_argument("plan_tiling requires finite overlap in [0, 1)");

    TilePlan plan;
    plan.orig_h = static_cast<std::int32_t>(image.height);
    plan.orig_w = static_cast<std::int32_t>(image.width);
    plan.padded_h = std::max(plan.orig_h, lq_tile);
    plan.padded_w = std::max(plan.orig_w, lq_tile);

    const std::int64_t out_h64 =
        static_cast<std::int64_t>(plan.padded_h) * static_cast<std::int64_t>(upscale_factor);
    const std::int64_t out_w64 =
        static_cast<std::int64_t>(plan.padded_w) * static_cast<std::int64_t>(upscale_factor);
    if (out_h64 <= 0 || out_w64 <= 0 ||
        static_cast<std::uint64_t>(out_h64) * static_cast<std::uint64_t>(out_w64) >
            kMaxOutputPixels) {
        throw std::invalid_argument("kandinsky_imagesr output resolution exceeds safety limit");
    }
    plan.out_h = static_cast<std::int32_t>(out_h64);
    plan.out_w = static_cast<std::int32_t>(out_w64);

    const std::int32_t stride = std::max<std::int32_t>(
        1, static_cast<std::int32_t>(static_cast<double>(lq_tile) * (1.0 - overlap)));
    plan.tops = tile_positions(plan.padded_h, lq_tile, stride);
    plan.lefts = tile_positions(plan.padded_w, lq_tile, stride);
    if (plan.tops.size() > kMaxTileCount || plan.lefts.size() > kMaxTileCount ||
        plan.tops.size() * plan.lefts.size() > kMaxTileCount) {
        throw std::invalid_argument("kandinsky_imagesr tile count exceeds safety limit");
    }
    return plan;
}

std::vector<std::int32_t> tile_positions(std::int32_t length, std::int32_t tile,
                                         std::int32_t stride) {
    if (length <= 0 || tile <= 0 || stride <= 0)
        throw std::invalid_argument("tile_positions requires positive length, tile, and stride");
    if (length <= tile)
        return {0};
    std::vector<std::int32_t> positions;
    for (std::int32_t pos = 0; pos < length - tile; pos += stride)
        positions.push_back(pos);
    if (positions.empty() || positions.back() + tile < length)
        positions.push_back(length - tile);
    return positions;
}

std::vector<float> boundary_aware_window(std::int32_t height, std::int32_t width, bool top,
                                         bool bottom, bool left, bool right) {
    if (height <= 0 || width <= 0)
        throw std::invalid_argument("boundary_aware_window requires positive dimensions");
    const auto wy = periodic_hann_1d(height, top, bottom);
    const auto wx = periodic_hann_1d(width, left, right);

    std::vector<float> window(static_cast<std::size_t>(height) * static_cast<std::size_t>(width));
    for (std::int32_t y = 0; y < height; ++y) {
        const double vy = wy[static_cast<std::size_t>(y)];
        float* row = window.data() + static_cast<std::size_t>(y) * static_cast<std::size_t>(width);
        for (std::int32_t x = 0; x < width; ++x)
            row[x] = static_cast<float>(vy * wx[static_cast<std::size_t>(x)]);
    }
    return window;
}

PaddedImage validate_and_pad_input(const internal::ImageView& image, std::int32_t min_tile) {
    validate_image_view(image);

    PaddedImage out;
    out.orig_h = static_cast<std::int32_t>(image.height);
    out.orig_w = static_cast<std::int32_t>(image.width);
    out.padded_h = std::max(out.orig_h, min_tile);
    out.padded_w = std::max(out.orig_w, min_tile);

    const std::size_t plane_size =
        static_cast<std::size_t>(out.padded_h) * static_cast<std::size_t>(out.padded_w);
    out.chw.resize(static_cast<std::size_t>(kChannels) * plane_size);

    const auto* u8_ptr = image.format == internal::ImageFormat::UInt8
                             ? static_cast<const std::uint8_t*>(image.data)
                             : nullptr;
    const auto* f32_ptr = image.format == internal::ImageFormat::Float32
                              ? static_cast<const float*>(image.data)
                              : nullptr;

    for (std::int32_t y = 0; y < out.orig_h; ++y) {
        for (std::int32_t x = 0; x < out.orig_w; ++x) {
            const std::size_t src_base =
                (static_cast<std::size_t>(y) * static_cast<std::size_t>(out.orig_w) +
                 static_cast<std::size_t>(x)) *
                static_cast<std::size_t>(kChannels);
            const std::size_t dst_off =
                static_cast<std::size_t>(y) * static_cast<std::size_t>(out.padded_w) +
                static_cast<std::size_t>(x);
            for (std::int32_t c = 0; c < kChannels; ++c) {
                float val = 0.0F;
                if (u8_ptr != nullptr) {
                    val =
                        static_cast<float>(u8_ptr[src_base + static_cast<std::size_t>(c)]) / 255.0F;
                } else {
                    val = f32_ptr[src_base + static_cast<std::size_t>(c)];
                    if (!std::isfinite(val) || val < 0.0F || val > 1.0F)
                        throw std::invalid_argument(
                            "kandinsky_imagesr requires finite Float32 RGB values in [0, 1]");
                }
                out.chw[static_cast<std::size_t>(c) * plane_size + dst_off] = val;
            }
        }
        // Replicate-pad right edge.
        for (std::int32_t c = 0; c < kChannels; ++c) {
            float* row = out.chw.data() + static_cast<std::size_t>(c) * plane_size +
                         static_cast<std::size_t>(y) * static_cast<std::size_t>(out.padded_w);
            const float edge = row[out.orig_w - 1];
            std::fill(row + out.orig_w, row + out.padded_w, edge);
        }
    }
    // Replicate-pad bottom edge.
    for (std::int32_t c = 0; c < kChannels; ++c) {
        float* plane = out.chw.data() + static_cast<std::size_t>(c) * plane_size;
        const float* last_row = plane + static_cast<std::size_t>(out.orig_h - 1) *
                                            static_cast<std::size_t>(out.padded_w);
        for (std::int32_t y = out.orig_h; y < out.padded_h; ++y) {
            float* dst_row =
                plane + static_cast<std::size_t>(y) * static_cast<std::size_t>(out.padded_w);
            std::copy(last_row, last_row + out.padded_w, dst_row);
        }
    }
    return out;
}

std::vector<float> extract_and_upscale_tile(const PaddedImage& padded, std::int32_t top,
                                            std::int32_t left, std::int32_t lq_tile,
                                            std::int32_t hr_tile) {
    if (top < 0 || left < 0 || top + lq_tile > padded.padded_h || left + lq_tile > padded.padded_w)
        throw std::invalid_argument("tile coordinates out of bounds");

    const std::size_t src_plane =
        static_cast<std::size_t>(padded.padded_h) * static_cast<std::size_t>(padded.padded_w);
    const std::size_t dst_plane =
        static_cast<std::size_t>(hr_tile) * static_cast<std::size_t>(hr_tile);
    std::vector<float> out(static_cast<std::size_t>(kChannels) * dst_plane);

    if (lq_tile == hr_tile) {
        for (std::int32_t c = 0; c < kChannels; ++c) {
            const float* src_c = padded.chw.data() + static_cast<std::size_t>(c) * src_plane;
            float* dst_c = out.data() + static_cast<std::size_t>(c) * dst_plane;
            for (std::int32_t y = 0; y < hr_tile; ++y) {
                const float* srow =
                    src_c +
                    static_cast<std::size_t>(top + y) * static_cast<std::size_t>(padded.padded_w) +
                    static_cast<std::size_t>(left);
                float* drow =
                    dst_c + static_cast<std::size_t>(y) * static_cast<std::size_t>(hr_tile);
                for (std::int32_t x = 0; x < hr_tile; ++x)
                    drow[x] = std::clamp(srow[x], 0.0F, 1.0F);
            }
        }
        return out;
    }

    const auto x_taps = build_bicubic_taps(lq_tile, hr_tile);
    const auto y_taps = build_bicubic_taps(lq_tile, hr_tile);
    std::vector<double> horiz(static_cast<std::size_t>(lq_tile) *
                              static_cast<std::size_t>(hr_tile));

    for (std::int32_t c = 0; c < kChannels; ++c) {
        const float* src_c = padded.chw.data() + static_cast<std::size_t>(c) * src_plane;
        float* dst_c = out.data() + static_cast<std::size_t>(c) * dst_plane;

        for (std::int32_t sy = 0; sy < lq_tile; ++sy) {
            const float* srow =
                src_c +
                static_cast<std::size_t>(top + sy) * static_cast<std::size_t>(padded.padded_w) +
                static_cast<std::size_t>(left);
            double* hrow =
                horiz.data() + static_cast<std::size_t>(sy) * static_cast<std::size_t>(hr_tile);
            for (std::int32_t dx = 0; dx < hr_tile; ++dx) {
                const auto& tap = x_taps[static_cast<std::size_t>(dx)];
                hrow[dx] = tap.w[0] * static_cast<double>(srow[tap.idx[0]]) +
                           tap.w[1] * static_cast<double>(srow[tap.idx[1]]) +
                           tap.w[2] * static_cast<double>(srow[tap.idx[2]]) +
                           tap.w[3] * static_cast<double>(srow[tap.idx[3]]);
            }
        }

        for (std::int32_t dy = 0; dy < hr_tile; ++dy) {
            const auto& tap = y_taps[static_cast<std::size_t>(dy)];
            const double* r0 = horiz.data() + static_cast<std::size_t>(tap.idx[0]) *
                                                  static_cast<std::size_t>(hr_tile);
            const double* r1 = horiz.data() + static_cast<std::size_t>(tap.idx[1]) *
                                                  static_cast<std::size_t>(hr_tile);
            const double* r2 = horiz.data() + static_cast<std::size_t>(tap.idx[2]) *
                                                  static_cast<std::size_t>(hr_tile);
            const double* r3 = horiz.data() + static_cast<std::size_t>(tap.idx[3]) *
                                                  static_cast<std::size_t>(hr_tile);
            float* drow = dst_c + static_cast<std::size_t>(dy) * static_cast<std::size_t>(hr_tile);
            for (std::int32_t dx = 0; dx < hr_tile; ++dx) {
                const double val =
                    tap.w[0] * r0[dx] + tap.w[1] * r1[dx] + tap.w[2] * r2[dx] + tap.w[3] * r3[dx];
                drow[dx] = static_cast<float>(std::clamp(val, 0.0, 1.0));
            }
        }
    }
    return out;
}

void accumulate_tile(const float* tile_chw, const float* window_hw, std::int32_t tile_size,
                     std::int32_t top_hr, std::int32_t left_hr, std::int32_t out_h,
                     std::int32_t out_w, std::vector<float>& accum_chw,
                     std::vector<float>& weight_hw) {
    const std::size_t tile_plane =
        static_cast<std::size_t>(tile_size) * static_cast<std::size_t>(tile_size);
    const std::size_t out_plane = static_cast<std::size_t>(out_h) * static_cast<std::size_t>(out_w);
    for (std::int32_t y = 0; y < tile_size; ++y) {
        const std::size_t src_row =
            static_cast<std::size_t>(y) * static_cast<std::size_t>(tile_size);
        const std::size_t dst_row =
            static_cast<std::size_t>(top_hr + y) * static_cast<std::size_t>(out_w) +
            static_cast<std::size_t>(left_hr);
        for (std::int32_t x = 0; x < tile_size; ++x) {
            const float w = window_hw[src_row + static_cast<std::size_t>(x)];
            weight_hw[dst_row + static_cast<std::size_t>(x)] += w;
            for (std::int32_t c = 0; c < kChannels; ++c) {
                const float v = tile_chw[static_cast<std::size_t>(c) * tile_plane + src_row +
                                         static_cast<std::size_t>(x)];
                if (!std::isfinite(v))
                    throw std::runtime_error("kandinsky_imagesr engine produced non-finite pixel");
                accum_chw[static_cast<std::size_t>(c) * out_plane + dst_row +
                          static_cast<std::size_t>(x)] += v * w;
            }
        }
    }
}

ImageResult finalize_blended_image(const std::vector<float>& accum_chw,
                                   const std::vector<float>& weight_hw, std::int32_t out_h,
                                   std::int32_t out_w, std::int32_t crop_h, std::int32_t crop_w) {
    ImageResult result;
    result.num_frames = 1;
    result.height = crop_h;
    result.width = crop_w;
    result.channels = kChannels;
    result.pixels.resize(static_cast<std::size_t>(crop_h) * static_cast<std::size_t>(crop_w) *
                         static_cast<std::size_t>(kChannels));

    const std::size_t out_plane = static_cast<std::size_t>(out_h) * static_cast<std::size_t>(out_w);
    for (std::int32_t y = 0; y < crop_h; ++y) {
        const std::size_t src_row = static_cast<std::size_t>(y) * static_cast<std::size_t>(out_w);
        const std::size_t dst_row = static_cast<std::size_t>(y) * static_cast<std::size_t>(crop_w);
        for (std::int32_t x = 0; x < crop_w; ++x) {
            const float w = weight_hw[src_row + static_cast<std::size_t>(x)];
            if (!std::isfinite(w) || w < 0.0F)
                throw std::runtime_error(
                    "kandinsky_imagesr tile blend weight must be non-negative");
            const float denom = std::max(w, 1e-6F);
            const std::size_t out_base =
                (dst_row + static_cast<std::size_t>(x)) * static_cast<std::size_t>(kChannels);
            for (std::int32_t c = 0; c < kChannels; ++c) {
                const float val = accum_chw[static_cast<std::size_t>(c) * out_plane + src_row +
                                            static_cast<std::size_t>(x)] /
                                  denom;
                if (!std::isfinite(val))
                    throw std::runtime_error("kandinsky_imagesr produced non-finite blended pixel");
                result.pixels[out_base + static_cast<std::size_t>(c)] = std::clamp(val, 0.0F, 1.0F);
            }
        }
    }
    return result;
}

} // namespace trtmc::kandinsky_imagesr
