/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/longcat_video_avatar/runtime/image_preprocess.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace trtmc::longcat_video_avatar {
namespace {

constexpr int kPillowPrecisionBits = 22;
constexpr std::int64_t kPillowRoundInit = std::int64_t{1} << (kPillowPrecisionBits - 1);

struct ResampleCoeffs {
    std::vector<std::int32_t> bounds; // [lo, count] per output index
    std::vector<std::int32_t> weights;
    std::int32_t ksize = 0;
};

// Separable antialiased bilinear (triangle) filter matching Pillow 11.3.0
// Image.Resampling.BILINEAR (src/libImaging/Resample.c, MIT-CMU License; see
// families/longcat_video_avatar/NOTICE): filter support widens to max(1.0, src / dst)
// when downsampling to prevent aliasing, and normalized filter weights are quantized
// to 22-bit signed fixed point.
// Computes coefficients only for the retained crop window [crop_offset, crop_offset + crop_len).
ResampleCoeffs build_bilinear_coeffs(std::int32_t src_size, std::int32_t full_dst_size,
                                     std::int32_t crop_offset, std::int32_t crop_len) {
    const double scale = static_cast<double>(src_size) / static_cast<double>(full_dst_size);
    const double filter_scale = std::max(1.0, scale);
    const double support = 1.0 * filter_scale;
    const std::int32_t ksize = static_cast<std::int32_t>(std::ceil(support)) * 2 + 1;

    ResampleCoeffs out;
    out.ksize = ksize;
    out.bounds.resize(static_cast<std::size_t>(crop_len) * 2U, 0);
    out.weights.assign(static_cast<std::size_t>(crop_len) * static_cast<std::size_t>(ksize), 0);

    std::vector<double> raw_weights(static_cast<std::size_t>(ksize), 0.0);
    constexpr double kFixedScale = static_cast<double>(1 << kPillowPrecisionBits);

    for (std::int32_t j = 0; j < crop_len; ++j) {
        const std::int32_t i = j + crop_offset;
        const double center = (static_cast<double>(i) + 0.5) * scale;
        std::int32_t xmin = static_cast<std::int32_t>(center - support + 0.5);
        if (xmin < 0) {
            xmin = 0;
        }
        std::int32_t xmax = static_cast<std::int32_t>(center + support + 0.5);
        if (xmax > src_size) {
            xmax = src_size;
        }
        const std::int32_t count = xmax - xmin;
        out.bounds[static_cast<std::size_t>(j) * 2U] = xmin;
        out.bounds[static_cast<std::size_t>(j) * 2U + 1U] = count;

        std::int32_t* wrow =
            out.weights.data() + static_cast<std::size_t>(j) * static_cast<std::size_t>(ksize);
        double wsum = 0.0;
        for (std::int32_t x = 0; x < count; ++x) {
            const double dist =
                std::abs((static_cast<double>(x + xmin) + 0.5 - center) / filter_scale);
            const double w = (dist < 1.0) ? (1.0 - dist) : 0.0;
            raw_weights[static_cast<std::size_t>(x)] = w;
            wsum += w;
        }
        for (std::int32_t x = 0; x < count; ++x) {
            const double norm =
                (wsum > 0.0) ? (raw_weights[static_cast<std::size_t>(x)] / wsum) : 0.0;
            const double scaled = norm * kFixedScale;
            wrow[x] = static_cast<std::int32_t>(scaled < 0.0 ? (-0.5 + scaled) : (0.5 + scaled));
        }
    }
    return out;
}

std::uint8_t clip_fixed_u8(std::int64_t acc) {
    const std::int64_t v = acc >> kPillowPrecisionBits;
    return static_cast<std::uint8_t>(std::clamp<std::int64_t>(v, 0LL, 255LL));
}

// Match Python round() (round-half-to-even) used by diffusers VideoProcessor resize_mode="crop".
std::int32_t round_ties_to_even(double v) {
    const double floored = std::floor(v);
    const double frac = v - floored;
    if (frac > 0.5) {
        return static_cast<std::int32_t>(floored + 1.0);
    }
    if (frac < 0.5) {
        return static_cast<std::int32_t>(floored);
    }
    const auto base = static_cast<std::int64_t>(floored);
    return static_cast<std::int32_t>((base % 2LL == 0LL) ? base : (base + 1LL));
}

} // namespace

std::vector<float> preprocess_conditioning_image(const std::uint8_t* rgb_hwc, std::int32_t src_w,
                                                 std::int32_t src_h, std::int32_t src_channels,
                                                 std::int32_t dst_w, std::int32_t dst_h) {
    if (rgb_hwc == nullptr || src_w <= 0 || src_h <= 0 || dst_w <= 0 || dst_h <= 0) {
        throw std::invalid_argument("Invalid conditioning image dimensions");
    }
    if (src_channels < 3) {
        throw std::invalid_argument("Conditioning image must have at least 3 channels (RGB/RGBA)");
    }

    const std::size_t plane = static_cast<std::size_t>(dst_h) * static_cast<std::size_t>(dst_w);
    std::vector<float> out(3U * plane, 0.0F);
    if (src_w == dst_w && src_h == dst_h) {
        for (std::int32_t y = 0; y < dst_h; ++y) {
            for (std::int32_t x = 0; x < dst_w; ++x) {
                const std::size_t pix =
                    static_cast<std::size_t>(y) * static_cast<std::size_t>(dst_w) +
                    static_cast<std::size_t>(x);
                const std::uint8_t* src_px = rgb_hwc + pix * static_cast<std::size_t>(src_channels);
                for (std::int32_t c = 0; c < 3; ++c) {
                    out[static_cast<std::size_t>(c) * plane + pix] =
                        (static_cast<float>(src_px[c]) / 127.5F) - 1.0F;
                }
            }
        }
        return out;
    }

    // Center-crop preserving aspect ratio (matches diffusers VideoProcessor resize_mode="crop").
    const double target_ratio = static_cast<double>(dst_w) / static_cast<double>(dst_h);
    const double src_ratio = static_cast<double>(src_w) / static_cast<double>(src_h);
    std::int32_t scaled_w = dst_w;
    std::int32_t scaled_h = dst_h;
    if (target_ratio > src_ratio) {
        scaled_w = dst_w;
        scaled_h = std::max<std::int32_t>(
            dst_h, round_ties_to_even((static_cast<double>(src_h) * static_cast<double>(dst_w)) /
                                      static_cast<double>(src_w)));
    } else {
        scaled_h = dst_h;
        scaled_w = std::max<std::int32_t>(
            dst_w, round_ties_to_even((static_cast<double>(src_w) * static_cast<double>(dst_h)) /
                                      static_cast<double>(src_h)));
    }
    const std::int32_t crop_left = (scaled_w - dst_w) / 2;
    const std::int32_t crop_top = (scaled_h - dst_h) / 2;

    const auto x_coeffs = build_bilinear_coeffs(src_w, scaled_w, crop_left, dst_w);
    const auto y_coeffs = build_bilinear_coeffs(src_h, scaled_h, crop_top, dst_h);

    // Restrict horizontal filtering to only the source rows touched by the cropped vertical window.
    std::int32_t sy_min = src_h;
    std::int32_t sy_max = 0;
    for (std::int32_t dy = 0; dy < dst_h; ++dy) {
        const std::int32_t ymin = y_coeffs.bounds[static_cast<std::size_t>(dy) * 2U];
        const std::int32_t count = y_coeffs.bounds[static_cast<std::size_t>(dy) * 2U + 1U];
        if (count > 0) {
            sy_min = std::min(sy_min, ymin);
            sy_max = std::max(sy_max, ymin + count);
        }
    }
    if (sy_min >= sy_max) {
        sy_min = 0;
        sy_max = 1;
    }
    const std::int32_t active_rows = sy_max - sy_min;

    // Horizontal pass over touched source rows, quantized to uint8 to match Pillow's two-pass
    // RGB resize (ImagingResampleHorizontal -> uint8 -> ImagingResampleVertical).
    std::vector<std::uint8_t> horiz(
        static_cast<std::size_t>(active_rows) * static_cast<std::size_t>(dst_w) * 3U, 0U);
    for (std::int32_t row = 0; row < active_rows; ++row) {
        const std::int32_t sy = sy_min + row;
        const std::uint8_t* src_row = rgb_hwc + static_cast<std::size_t>(sy) *
                                                    static_cast<std::size_t>(src_w) *
                                                    static_cast<std::size_t>(src_channels);
        std::uint8_t* dst_row =
            horiz.data() + static_cast<std::size_t>(row) * static_cast<std::size_t>(dst_w) * 3U;
        for (std::int32_t dx = 0; dx < dst_w; ++dx) {
            const std::int32_t xmin = x_coeffs.bounds[static_cast<std::size_t>(dx) * 2U];
            const std::int32_t count = x_coeffs.bounds[static_cast<std::size_t>(dx) * 2U + 1U];
            const std::int32_t* wrow =
                x_coeffs.weights.data() +
                static_cast<std::size_t>(dx) * static_cast<std::size_t>(x_coeffs.ksize);
            std::int64_t acc0 = kPillowRoundInit;
            std::int64_t acc1 = kPillowRoundInit;
            std::int64_t acc2 = kPillowRoundInit;
            for (std::int32_t k = 0; k < count; ++k) {
                const std::int64_t w = static_cast<std::int64_t>(wrow[k]);
                const std::uint8_t* p = src_row + static_cast<std::size_t>(xmin + k) *
                                                      static_cast<std::size_t>(src_channels);
                acc0 += w * static_cast<std::int64_t>(p[0]);
                acc1 += w * static_cast<std::int64_t>(p[1]);
                acc2 += w * static_cast<std::int64_t>(p[2]);
            }
            dst_row[static_cast<std::size_t>(dx) * 3U + 0U] = clip_fixed_u8(acc0);
            dst_row[static_cast<std::size_t>(dx) * 3U + 1U] = clip_fixed_u8(acc1);
            dst_row[static_cast<std::size_t>(dx) * 3U + 2U] = clip_fixed_u8(acc2);
        }
    }

    // Vertical pass over cropped output rows, rounded to uint8 before [-1, 1] float normalization.
    for (std::int32_t dy = 0; dy < dst_h; ++dy) {
        const std::int32_t ymin = y_coeffs.bounds[static_cast<std::size_t>(dy) * 2U];
        const std::int32_t count = y_coeffs.bounds[static_cast<std::size_t>(dy) * 2U + 1U];
        const std::int32_t* wrow =
            y_coeffs.weights.data() +
            static_cast<std::size_t>(dy) * static_cast<std::size_t>(y_coeffs.ksize);
        for (std::int32_t dx = 0; dx < dst_w; ++dx) {
            std::int64_t acc0 = kPillowRoundInit;
            std::int64_t acc1 = kPillowRoundInit;
            std::int64_t acc2 = kPillowRoundInit;
            for (std::int32_t k = 0; k < count; ++k) {
                const std::int64_t w = static_cast<std::int64_t>(wrow[k]);
                const std::uint8_t* p =
                    horiz.data() +
                    (static_cast<std::size_t>(ymin + k - sy_min) * static_cast<std::size_t>(dst_w) +
                     static_cast<std::size_t>(dx)) *
                        3U;
                acc0 += w * static_cast<std::int64_t>(p[0]);
                acc1 += w * static_cast<std::int64_t>(p[1]);
                acc2 += w * static_cast<std::int64_t>(p[2]);
            }
            const std::size_t pix = static_cast<std::size_t>(dy) * static_cast<std::size_t>(dst_w) +
                                    static_cast<std::size_t>(dx);
            out[0U * plane + pix] = (static_cast<float>(clip_fixed_u8(acc0)) / 127.5F) - 1.0F;
            out[1U * plane + pix] = (static_cast<float>(clip_fixed_u8(acc1)) / 127.5F) - 1.0F;
            out[2U * plane + pix] = (static_cast<float>(clip_fixed_u8(acc2)) / 127.5F) - 1.0F;
        }
    }
    return out;
}

void postprocess_video_frames(const float* chw_frames, std::int32_t num_frames, std::int32_t height,
                              std::int32_t width, std::uint8_t* dst_rgb) {
    const std::size_t plane = static_cast<std::size_t>(height) * static_cast<std::size_t>(width);
    const std::size_t frame_stride = 3U * plane;
    for (std::int32_t f = 0; f < num_frames; ++f) {
        const float* src_f = chw_frames + static_cast<std::size_t>(f) * frame_stride;
        std::uint8_t* dst_f = dst_rgb + static_cast<std::size_t>(f) * frame_stride;
        for (std::size_t i = 0; i < plane; ++i) {
            for (std::int32_t c = 0; c < 3; ++c) {
                const float v = std::clamp(
                    (src_f[static_cast<std::size_t>(c) * plane + i] * 0.5F) + 0.5F, 0.0F, 1.0F);
                dst_f[i * 3U + static_cast<std::size_t>(c)] =
                    static_cast<std::uint8_t>(std::floor(v * 255.0F + 0.5F));
            }
        }
    }
}

} // namespace trtmc::longcat_video_avatar
