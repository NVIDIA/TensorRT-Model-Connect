/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/omdet_turbo/runtime/image_preprocess.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

namespace trtmc::omdet_turbo {
namespace {

constexpr std::uint64_t kMaxResizeWorkingBytes = 256ULL * 1024ULL * 1024ULL;

struct ResampleCoeffs {
    std::int32_t ksize{0};
    std::vector<std::int32_t> bounds; // [dst * 2]: (xmin, count)
    std::vector<double> weights;      // [dst * ksize]
};

std::uint64_t estimate_coeff_bytes(std::int32_t src_size, std::int32_t dst_size) {
    const double scale = static_cast<double>(src_size) / static_cast<double>(dst_size);
    const double support = scale > 1.0 ? scale : 1.0;
    const double ceil_support = std::ceil(support);
    if (!std::isfinite(ceil_support) ||
        ceil_support > static_cast<double>((std::numeric_limits<std::int32_t>::max() - 1) / 2)) {
        throw std::invalid_argument("omdet_turbo bilinear kernel support overflows int32");
    }
    const auto ksize = static_cast<std::uint64_t>(static_cast<std::int32_t>(ceil_support) * 2 + 1);
    const auto dst_u = static_cast<std::uint64_t>(dst_size);
    if (dst_u > (std::numeric_limits<std::uint64_t>::max() / sizeof(double)) / ksize)
        throw std::invalid_argument("omdet_turbo bilinear weight table overflows size_t");
    const std::uint64_t weight_bytes = dst_u * ksize * sizeof(double);
    const std::uint64_t bound_bytes = dst_u * 2ULL * sizeof(std::int32_t);
    if (weight_bytes > std::numeric_limits<std::uint64_t>::max() - bound_bytes)
        throw std::invalid_argument("omdet_turbo bilinear coefficient table overflows size_t");
    return weight_bytes + bound_bytes;
}

ResampleCoeffs compute_bilinear_coeffs(std::int32_t src_size, std::int32_t dst_size) {
    const double scale = static_cast<double>(src_size) / static_cast<double>(dst_size);
    const double filter_scale = scale > 1.0 ? scale : 1.0;
    const double support = filter_scale;
    const double ceil_support = std::ceil(support);
    if (!std::isfinite(ceil_support) ||
        ceil_support > static_cast<double>((std::numeric_limits<std::int32_t>::max() - 1) / 2)) {
        throw std::invalid_argument("omdet_turbo bilinear kernel support overflows int32");
    }
    const auto ksize = static_cast<std::int32_t>(ceil_support) * 2 + 1;
    const auto dst_u = static_cast<std::size_t>(dst_size);
    const auto ksize_u = static_cast<std::size_t>(ksize);
    if (dst_u > std::numeric_limits<std::size_t>::max() / ksize_u / sizeof(double))
        throw std::invalid_argument("omdet_turbo bilinear weight table overflows size_t");

    ResampleCoeffs result;
    result.ksize = ksize;
    result.bounds.resize(dst_u * 2U);
    result.weights.assign(dst_u * ksize_u, 0.0);

    const double src_limit = static_cast<double>(src_size);
    for (std::int32_t out = 0; out < dst_size; ++out) {
        const double center = (static_cast<double>(out) + 0.5) * scale;
        const double lo_d = std::clamp(std::floor(center - support), 0.0, src_limit);
        const double hi_d = std::clamp(std::ceil(center + support), 0.0, src_limit);
        const auto xmin = static_cast<std::int32_t>(lo_d);
        const auto xmax = static_cast<std::int32_t>(hi_d);
        const std::int32_t count = xmax - xmin;

        double total = 0.0;
        const std::size_t row_off = static_cast<std::size_t>(out) * static_cast<std::size_t>(ksize);
        for (std::int32_t i = 0; i < count; ++i) {
            const double dist =
                std::abs((static_cast<double>(xmin + i) + 0.5) - center) / filter_scale;
            const double w = dist < 1.0 ? (1.0 - dist) : 0.0;
            result.weights[row_off + static_cast<std::size_t>(i)] = w;
            total += w;
        }
        if (total > 0.0) {
            const double inv = 1.0 / total;
            for (std::int32_t i = 0; i < count; ++i)
                result.weights[row_off + static_cast<std::size_t>(i)] *= inv;
        } else if (count > 0) {
            result.weights[row_off] = 1.0;
        }
        result.bounds[static_cast<std::size_t>(out) * 2U] = xmin;
        result.bounds[static_cast<std::size_t>(out) * 2U + 1U] = count;
    }
    return result;
}

} // namespace

std::vector<float> preprocess_image(const float* pixels, std::int32_t image_height,
                                    std::int32_t image_width, const PreprocessConfig& config) {
    if (pixels == nullptr || image_height <= 0 || image_width <= 0)
        throw std::invalid_argument("omdet_turbo preprocessing received an empty image");
    const std::int32_t out_h = config.input_image_h;
    const std::int32_t out_w = config.input_image_w;
    if (out_h <= 0 || out_w <= 0)
        throw std::invalid_argument("omdet_turbo target image dimensions must be positive");
    if (!std::isfinite(config.pixel_scale) || config.pixel_scale <= 0.0F)
        throw std::invalid_argument("omdet_turbo pixel_scale must be positive and finite");
    for (std::size_t c = 0; c < 3; ++c) {
        if (!std::isfinite(config.image_mean[c]) || !std::isfinite(config.image_std[c]) ||
            config.image_std[c] <= 0.0F) {
            throw std::invalid_argument("omdet_turbo normalization parameters are invalid");
        }
    }

    if (image_height != out_h || image_width != out_w) {
        const std::uint64_t horiz_first_px =
            static_cast<std::uint64_t>(image_height) * static_cast<std::uint64_t>(out_w);
        const std::uint64_t vert_first_px =
            static_cast<std::uint64_t>(out_h) * static_cast<std::uint64_t>(image_width);
        const std::uint64_t min_tmp_px = std::min(horiz_first_px, vert_first_px);
        if (min_tmp_px > kMaxResizeWorkingBytes / (3ULL * sizeof(double))) {
            throw std::invalid_argument(
                "omdet_turbo resize intermediate buffer exceeds 256 MiB working-memory budget");
        }
        const std::uint64_t tmp_bytes = min_tmp_px * 3ULL * sizeof(double);
        const std::uint64_t horiz_bytes = estimate_coeff_bytes(image_width, out_w);
        const std::uint64_t vert_bytes = estimate_coeff_bytes(image_height, out_h);
        if (horiz_bytes > kMaxResizeWorkingBytes || vert_bytes > kMaxResizeWorkingBytes ||
            horiz_bytes + vert_bytes > kMaxResizeWorkingBytes - tmp_bytes) {
            throw std::invalid_argument("omdet_turbo resize working memory exceeds 256 MiB budget");
        }
    }

    const std::size_t src_count =
        static_cast<std::size_t>(image_height) * static_cast<std::size_t>(image_width) * 3U;
    for (std::size_t i = 0; i < src_count; ++i) {
        if (!std::isfinite(pixels[i]) || pixels[i] < 0.0F || pixels[i] > 1.0F) {
            throw std::invalid_argument(
                "omdet_turbo input image pixels must be finite and lie in [0, 1]");
        }
    }

    std::vector<float> out(3U * static_cast<std::size_t>(out_h) * static_cast<std::size_t>(out_w));
    const auto plane_stride = static_cast<std::size_t>(out_h) * static_cast<std::size_t>(out_w);

    if (image_height == out_h && image_width == out_w) {
        for (std::int32_t y = 0; y < out_h; ++y) {
            for (std::int32_t x = 0; x < out_w; ++x) {
                const std::size_t src_idx =
                    (static_cast<std::size_t>(y) * static_cast<std::size_t>(out_w) +
                     static_cast<std::size_t>(x)) *
                    3U;
                const std::size_t dst_px =
                    static_cast<std::size_t>(y) * static_cast<std::size_t>(out_w) +
                    static_cast<std::size_t>(x);
                for (std::size_t c = 0; c < 3; ++c) {
                    const double val = (static_cast<double>(pixels[src_idx + c]) *
                                            static_cast<double>(config.pixel_scale) -
                                        static_cast<double>(config.image_mean[c])) /
                                       static_cast<double>(config.image_std[c]);
                    out[c * plane_stride + dst_px] = static_cast<float>(val);
                }
            }
        }
        return out;
    }

    // Separable Pillow-compatible bilinear resample; choose the pass order with the smaller
    // intermediate buffer so shrinking an axis happens before expanding the other.
    const auto horiz = compute_bilinear_coeffs(image_width, out_w);
    const auto vert = compute_bilinear_coeffs(image_height, out_h);

    const std::uint64_t horiz_first_px =
        static_cast<std::uint64_t>(image_height) * static_cast<std::uint64_t>(out_w);
    const std::uint64_t vert_first_px =
        static_cast<std::uint64_t>(out_h) * static_cast<std::uint64_t>(image_width);
    const std::uint64_t min_tmp_px = std::min(horiz_first_px, vert_first_px);
    if (min_tmp_px > std::numeric_limits<std::size_t>::max() / 3U / sizeof(double))
        throw std::invalid_argument("omdet_turbo resize intermediate buffer overflows size_t");

    if (horiz_first_px <= vert_first_px) {
        std::vector<double> tmp(static_cast<std::size_t>(horiz_first_px) * 3U);
        for (std::int32_t y = 0; y < image_height; ++y) {
            const std::size_t src_row =
                static_cast<std::size_t>(y) * static_cast<std::size_t>(image_width) * 3U;
            const std::size_t tmp_row =
                static_cast<std::size_t>(y) * static_cast<std::size_t>(out_w) * 3U;
            for (std::int32_t ox = 0; ox < out_w; ++ox) {
                const std::int32_t xmin = horiz.bounds[static_cast<std::size_t>(ox) * 2U];
                const std::int32_t count = horiz.bounds[static_cast<std::size_t>(ox) * 2U + 1U];
                const double* w_ptr = &horiz.weights[static_cast<std::size_t>(ox) *
                                                     static_cast<std::size_t>(horiz.ksize)];
                double acc0 = 0.0;
                double acc1 = 0.0;
                double acc2 = 0.0;
                for (std::int32_t i = 0; i < count; ++i) {
                    const double w = w_ptr[i];
                    const std::size_t base = src_row + static_cast<std::size_t>(xmin + i) * 3U;
                    acc0 += w * static_cast<double>(pixels[base]);
                    acc1 += w * static_cast<double>(pixels[base + 1U]);
                    acc2 += w * static_cast<double>(pixels[base + 2U]);
                }
                const std::size_t dst_idx = tmp_row + static_cast<std::size_t>(ox) * 3U;
                tmp[dst_idx] = acc0;
                tmp[dst_idx + 1U] = acc1;
                tmp[dst_idx + 2U] = acc2;
            }
        }

        for (std::int32_t oy = 0; oy < out_h; ++oy) {
            const std::int32_t ymin = vert.bounds[static_cast<std::size_t>(oy) * 2U];
            const std::int32_t count = vert.bounds[static_cast<std::size_t>(oy) * 2U + 1U];
            const double* w_ptr =
                &vert.weights[static_cast<std::size_t>(oy) * static_cast<std::size_t>(vert.ksize)];
            for (std::int32_t ox = 0; ox < out_w; ++ox) {
                double acc0 = 0.0;
                double acc1 = 0.0;
                double acc2 = 0.0;
                for (std::int32_t i = 0; i < count; ++i) {
                    const double w = w_ptr[i];
                    const std::size_t base =
                        (static_cast<std::size_t>(ymin + i) * static_cast<std::size_t>(out_w) +
                         static_cast<std::size_t>(ox)) *
                        3U;
                    acc0 += w * tmp[base];
                    acc1 += w * tmp[base + 1U];
                    acc2 += w * tmp[base + 2U];
                }
                const std::array<double, 3> rgb{acc0, acc1, acc2};
                const std::size_t dst_px =
                    static_cast<std::size_t>(oy) * static_cast<std::size_t>(out_w) +
                    static_cast<std::size_t>(ox);
                for (std::size_t c = 0; c < 3; ++c) {
                    const double val = (rgb[c] * static_cast<double>(config.pixel_scale) -
                                        static_cast<double>(config.image_mean[c])) /
                                       static_cast<double>(config.image_std[c]);
                    out[c * plane_stride + dst_px] = static_cast<float>(val);
                }
            }
        }
    } else {
        std::vector<double> tmp(static_cast<std::size_t>(vert_first_px) * 3U);
        for (std::int32_t oy = 0; oy < out_h; ++oy) {
            const std::int32_t ymin = vert.bounds[static_cast<std::size_t>(oy) * 2U];
            const std::int32_t count = vert.bounds[static_cast<std::size_t>(oy) * 2U + 1U];
            const double* w_ptr =
                &vert.weights[static_cast<std::size_t>(oy) * static_cast<std::size_t>(vert.ksize)];
            const std::size_t tmp_row =
                static_cast<std::size_t>(oy) * static_cast<std::size_t>(image_width) * 3U;
            for (std::int32_t x = 0; x < image_width; ++x) {
                double acc0 = 0.0;
                double acc1 = 0.0;
                double acc2 = 0.0;
                for (std::int32_t i = 0; i < count; ++i) {
                    const double w = w_ptr[i];
                    const std::size_t base = (static_cast<std::size_t>(ymin + i) *
                                                  static_cast<std::size_t>(image_width) +
                                              static_cast<std::size_t>(x)) *
                                             3U;
                    acc0 += w * static_cast<double>(pixels[base]);
                    acc1 += w * static_cast<double>(pixels[base + 1U]);
                    acc2 += w * static_cast<double>(pixels[base + 2U]);
                }
                const std::size_t dst_idx = tmp_row + static_cast<std::size_t>(x) * 3U;
                tmp[dst_idx] = acc0;
                tmp[dst_idx + 1U] = acc1;
                tmp[dst_idx + 2U] = acc2;
            }
        }

        for (std::int32_t oy = 0; oy < out_h; ++oy) {
            const std::size_t tmp_row =
                static_cast<std::size_t>(oy) * static_cast<std::size_t>(image_width) * 3U;
            for (std::int32_t ox = 0; ox < out_w; ++ox) {
                const std::int32_t xmin = horiz.bounds[static_cast<std::size_t>(ox) * 2U];
                const std::int32_t count = horiz.bounds[static_cast<std::size_t>(ox) * 2U + 1U];
                const double* w_ptr = &horiz.weights[static_cast<std::size_t>(ox) *
                                                     static_cast<std::size_t>(horiz.ksize)];
                double acc0 = 0.0;
                double acc1 = 0.0;
                double acc2 = 0.0;
                for (std::int32_t i = 0; i < count; ++i) {
                    const double w = w_ptr[i];
                    const std::size_t base = tmp_row + static_cast<std::size_t>(xmin + i) * 3U;
                    acc0 += w * tmp[base];
                    acc1 += w * tmp[base + 1U];
                    acc2 += w * tmp[base + 2U];
                }
                const std::array<double, 3> rgb{acc0, acc1, acc2};
                const std::size_t dst_px =
                    static_cast<std::size_t>(oy) * static_cast<std::size_t>(out_w) +
                    static_cast<std::size_t>(ox);
                for (std::size_t c = 0; c < 3; ++c) {
                    const double val = (rgb[c] * static_cast<double>(config.pixel_scale) -
                                        static_cast<double>(config.image_mean[c])) /
                                       static_cast<double>(config.image_std[c]);
                    out[c * plane_stride + dst_px] = static_cast<float>(val);
                }
            }
        }
    }
    return out;
}

} // namespace trtmc::omdet_turbo
