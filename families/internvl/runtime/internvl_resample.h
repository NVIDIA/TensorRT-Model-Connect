/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

// 8-bit RGB resize that reproduces the reference image processor exactly: the
// GotOcr2 fast processor resizes uint8 tensors with PyTorch's antialiased
// bicubic interpolation, a separable fixed-point filter that rounds to 8 bits
// after the width pass and after the height pass.
//
// The tap and int16 weight-precision computation is adapted from PyTorch
// v2.12.0, aten/src/ATen/native/cpu/UpSampleKernel.cpp
// (_compute_indices_min_size_weights_aa and _compute_index_ranges_int16_weights),
// BSD-3-Clause. PyTorch derives that code from Pillow-SIMD's Resample.c
// (MIT-CMU License). The notices are reproduced in families/internvl/NOTICE.

#include "trtmc/runtime/span.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

namespace trtmc {
namespace internvl {

// Run fn(begin, end) over [0, count) split into contiguous chunks on up to
// eight threads. The caller's thread takes the first chunk and any chunk whose
// thread cannot be started, so every started thread is always joined. fn must
// not throw.
template <typename Fn>
inline void parallel_chunks(int32_t count, int32_t min_chunk, Fn&& fn) {
    const auto cores = static_cast<int32_t>(std::max(1U, std::thread::hardware_concurrency()));
    const int32_t workers =
        std::clamp(count / std::max(min_chunk, int32_t{1}), int32_t{1}, std::min(cores, 8));
    if (workers <= 1) {
        fn(0, count);
        return;
    }
    const int32_t chunk = static_cast<int32_t>((int64_t{count} + workers - 1) / workers);
    std::vector<std::thread> threads;
    threads.reserve(static_cast<std::size_t>(workers - 1));
    for (int64_t offset = chunk; offset < count; offset += chunk) {
        const int32_t begin = static_cast<int32_t>(offset);
        const int32_t end = static_cast<int32_t>(std::min<int64_t>(count, offset + chunk));
        try {
            threads.emplace_back([&fn, begin, end] { fn(begin, end); });
        } catch (const std::system_error&) {
            fn(begin, end);
        }
    }
    fn(0, std::min(count, chunk));
    for (auto& thread : threads)
        thread.join();
}

struct ResampleTaps {
    int32_t first{0};
    std::vector<int32_t> weights;
};

struct ResamplePlan {
    std::vector<ResampleTaps> rows;
    int32_t precision{0};
};

// PyTorch's antialiased bicubic kernel (a = -0.5).
inline double torch_aa_bicubic(double x) {
    constexpr double a = -0.5;
    x = std::abs(x);
    if (x < 1.0)
        return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
    if (x < 2.0)
        return (((x - 5.0) * x + 8.0) * x - 4.0) * a;
    return 0.0;
}

inline int32_t fixed_point(double weight, int32_t precision) {
    const double scaled = weight * static_cast<double>(1 << precision);
    return static_cast<int32_t>(weight < 0.0 ? -0.5 + scaled : 0.5 + scaled);
}

// Normalized filter taps for every output position, as PyTorch's
// _compute_indices_weights_aa computes them.
template <typename Filter>
inline std::vector<std::pair<int32_t, std::vector<double>>>
resample_taps(int32_t in_size, int32_t out_size, double support_radius, Filter filter) {
    const double scale = static_cast<double>(in_size) / static_cast<double>(out_size);
    const double filter_scale = std::max(scale, 1.0);
    const double support = support_radius * filter_scale;
    const double inverse_filter_scale = 1.0 / filter_scale;
    std::vector<std::pair<int32_t, std::vector<double>>> taps(static_cast<std::size_t>(out_size));
    for (int32_t index = 0; index < out_size; ++index) {
        const double center = (static_cast<double>(index) + 0.5) * scale;
        const auto first = static_cast<int32_t>(
            std::clamp(center - support + 0.5, 0.0, static_cast<double>(in_size)));
        const auto count = static_cast<int32_t>(std::clamp(center + support + 0.5, 0.0,
                                                           static_cast<double>(in_size))) -
                           first;
        std::vector<double> weights(static_cast<std::size_t>(std::max(count, 0)));
        double total = 0.0;
        for (int32_t tap = 0; tap < count; ++tap) {
            weights[static_cast<std::size_t>(tap)] =
                filter((static_cast<double>(tap + first) - center + 0.5) * inverse_filter_scale);
            total += weights[static_cast<std::size_t>(tap)];
        }
        if (total != 0.0)
            for (auto& weight : weights)
                weight /= total;
        taps[static_cast<std::size_t>(index)] = {first, std::move(weights)};
    }
    return taps;
}

// PyTorch: int16 coefficients with the largest precision that keeps the
// biggest weight representable.
inline ResamplePlan torch_aa_bicubic_plan(int32_t in_size, int32_t out_size) {
    const auto taps = resample_taps(in_size, out_size, 2.0, torch_aa_bicubic);
    double largest = 0.0;
    for (const auto& [first, weights] : taps)
        for (const double weight : weights)
            largest = std::max(largest, std::abs(weight));
    ResamplePlan plan;
    while (plan.precision < 22 &&
           static_cast<int32_t>(0.5 + largest * static_cast<double>(1 << (plan.precision + 1))) <
               (1 << 15))
        ++plan.precision;
    for (const auto& [first, weights] : taps) {
        ResampleTaps row{first, {}};
        for (const double weight : weights)
            row.weights.push_back(fixed_point(weight, plan.precision));
        plan.rows.push_back(std::move(row));
    }
    return plan;
}

// Resample one axis of an HWC uint8 RGB image, rounding to 8 bits.
inline std::vector<uint8_t> resample_rgb_axis(Span<const uint8_t> src, int32_t height,
                                              int32_t width, const ResamplePlan& plan,
                                              bool along_width) {
    const auto out_height = along_width ? height : static_cast<int32_t>(plan.rows.size());
    const auto out_width = along_width ? static_cast<int32_t>(plan.rows.size()) : width;
    std::vector<uint8_t> out(static_cast<std::size_t>(out_height) * out_width * 3U);
    const int64_t half = int64_t{1} << (plan.precision - 1);
    // Output rows are independent: split them across threads (same arithmetic).
    parallel_chunks(out_height, 8, [&](int32_t y_begin, int32_t y_end) {
        for (int32_t y = y_begin; y < y_end; ++y) {
            for (int32_t x = 0; x < out_width; ++x) {
                const auto& row = plan.rows[static_cast<std::size_t>(along_width ? x : y)];
                for (int32_t c = 0; c < 3; ++c) {
                    int64_t sum = half;
                    for (std::size_t tap = 0; tap < row.weights.size(); ++tap) {
                        const auto source = static_cast<int32_t>(tap) + row.first;
                        const auto sy = along_width ? y : source;
                        const auto sx = along_width ? source : x;
                        sum += static_cast<int64_t>(
                                   src[(static_cast<std::size_t>(sy) * width + sx) * 3U + c]) *
                               row.weights[tap];
                    }
                    out[(static_cast<std::size_t>(y) * out_width + x) * 3U + c] =
                        static_cast<uint8_t>(std::clamp<int64_t>(sum >> plan.precision, 0, 255));
                }
            }
        }
    });
    return out;
}

// F.interpolate(uint8 NCHW, mode="bicubic", align_corners=False,
// antialias=True) on CPU: the width pass first, then the height pass.
inline std::vector<uint8_t> torch_aa_bicubic_resize_rgb(Span<const uint8_t> src, int32_t height,
                                                        int32_t width, int32_t out_height,
                                                        int32_t out_width) {
    if (height <= 0 || width <= 0 || out_height <= 0 || out_width <= 0 || !src.data() ||
        static_cast<size_t>(height) > PTRDIFF_MAX / 3 / static_cast<size_t>(width) ||
        static_cast<size_t>(out_height) > PTRDIFF_MAX / 3 / static_cast<size_t>(out_width) ||
        src.size() != static_cast<std::size_t>(height) * width * 3U)
        throw std::invalid_argument("torch_aa_bicubic_resize_rgb: invalid image geometry");
    if (out_width == width) {
        if (out_height == height)
            return {src.begin(), src.end()};
        return resample_rgb_axis(src, height, width, torch_aa_bicubic_plan(height, out_height),
                                 false);
    }
    const auto horizontal = torch_aa_bicubic_plan(width, out_width);
    if (out_height == height)
        return resample_rgb_axis(src, height, width, horizontal, true);
    const auto vertical = torch_aa_bicubic_plan(height, out_height);
    if (out_width > width && out_height < height) {
        // Keep the original integer horizontal rounding while expanding a narrow row. Streaming
        // the filtered rows avoids materializing the input height times the expanded output width.
        const auto stride = static_cast<size_t>(out_width) * 3;
        std::vector<uint8_t> out(static_cast<size_t>(out_height) * stride);
        std::vector<int64_t> sums(stride);
        const auto half_x = int64_t{1} << (horizontal.precision - 1);
        const auto half_y = int64_t{1} << (vertical.precision - 1);
        for (size_t y = 0; y < vertical.rows.size(); ++y) {
            std::fill(sums.begin(), sums.end(), half_y);
            const auto& yt = vertical.rows[y];
            for (size_t j = 0; j < yt.weights.size(); ++j) {
                const auto* line = src.data() + (static_cast<size_t>(yt.first) + j) *
                                                    static_cast<size_t>(width) * 3;
                for (size_t x = 0; x < horizontal.rows.size(); ++x) {
                    const auto& xt = horizontal.rows[x];
                    for (size_t c = 0; c < 3; ++c) {
                        auto sum = half_x;
                        for (size_t i = 0; i < xt.weights.size(); ++i)
                            sum += static_cast<int64_t>(
                                       line[(static_cast<size_t>(xt.first) + i) * 3 + c]) *
                                   xt.weights[i];
                        sums[3 * x + c] +=
                            std::clamp<int64_t>(sum >> horizontal.precision, 0, 255) *
                            yt.weights[j];
                    }
                }
            }
            for (size_t x = 0; x < stride; ++x)
                out[y * stride + x] = static_cast<uint8_t>(
                    std::clamp<int64_t>(sums[x] >> vertical.precision, 0, 255));
        }
        return out;
    }
    auto resized = resample_rgb_axis(src, height, width, horizontal, true);
    return resample_rgb_axis({resized.data(), resized.size()}, height, out_width, vertical, false);
}
inline std::vector<uint8_t> torch_aa_bicubic_resize_rgb(const std::vector<uint8_t>& src,
                                                        int32_t height, int32_t width,
                                                        int32_t out_height, int32_t out_width) {
    return torch_aa_bicubic_resize_rgb({src.data(), src.size()}, height, width, out_height,
                                       out_width);
}
} // namespace internvl
} // namespace trtmc
