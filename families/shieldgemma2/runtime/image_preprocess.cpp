/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// The antialiased bilinear resize reproduces Gemma3ImageProcessorFast, which
// resizes uint8 tensors with PyTorch's separable fixed-point kernel. The tap
// and int16 weight-precision computation is adapted from PyTorch v2.12.0,
// aten/src/ATen/native/cpu/UpSampleKernel.cpp
// (_compute_indices_min_size_weights_aa, _compute_index_ranges_int16_weights)
// and UpSampleKernelAVXAntialias.h, BSD-3-Clause. PyTorch derives that code
// from Pillow-SIMD's Resample.c (MIT-CMU License). The notices are reproduced
// in families/shieldgemma2/NOTICE.

#include "families/shieldgemma2/runtime/image_preprocess.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <utility>

namespace trtmc::shieldgemma2 {
namespace {

constexpr std::int32_t kResampleBilinear = 2;
constexpr std::int32_t kMaxImageDim = 32768;
constexpr std::size_t kMaxInputPixels = 64'000'000U;

struct Taps {
    std::int64_t first{0};
    std::vector<std::int32_t> weights;
};

struct ResamplePlan {
    std::vector<Taps> rows;
    std::int32_t precision{0};
};

double triangle_filter(double x) {
    x = std::abs(x);
    return x < 1.0 ? 1.0 - x : 0.0;
}

std::size_t checked_rgb_elements(std::int32_t height, std::int32_t width) {
    if (height <= 0 || width <= 0 || height > kMaxImageDim || width > kMaxImageDim)
        throw std::invalid_argument("shieldgemma2 image dimensions are out of supported range");
    const auto h = static_cast<std::size_t>(height);
    const auto w = static_cast<std::size_t>(width);
    if (h > kMaxInputPixels / w ||
        h > std::numeric_limits<std::size_t>::max() / w / 3U / sizeof(float))
        throw std::invalid_argument("shieldgemma2 image pixel count exceeds supported budget");
    return h * w * 3U;
}

ResamplePlan build_bilinear_plan(std::int64_t in_size, std::int64_t out_size) {
    const double scale = static_cast<double>(in_size) / static_cast<double>(out_size);
    const double support = scale >= 1.0 ? scale : 1.0;
    const double inverse = scale >= 1.0 ? 1.0 / scale : 1.0;
    const auto max_taps = static_cast<std::int64_t>(std::ceil(support)) * 2 + 1;
    std::vector<std::pair<std::int64_t, std::vector<double>>> taps(
        static_cast<std::size_t>(out_size));
    double largest = 0.0;
    for (std::int64_t i = 0; i < out_size; ++i) {
        const double center = scale * (static_cast<double>(i) + 0.5);
        const auto first =
            std::max(static_cast<std::int64_t>(center - support + 0.5), std::int64_t{0});
        auto count = std::min(static_cast<std::int64_t>(center + support + 0.5), in_size) - first;
        count = std::clamp(count, std::int64_t{0}, max_taps);
        std::vector<double> weights(static_cast<std::size_t>(count));
        double total = 0.0;
        for (std::int64_t j = 0; j < count; ++j) {
            weights[static_cast<std::size_t>(j)] =
                triangle_filter((static_cast<double>(j + first) - center + 0.5) * inverse);
            total += weights[static_cast<std::size_t>(j)];
        }
        if (total > 0.0) {
            for (auto& weight : weights) {
                weight /= total;
                largest = std::max(largest, weight);
            }
        }
        taps[static_cast<std::size_t>(i)] = {first, std::move(weights)};
    }
    ResamplePlan plan;
    for (plan.precision = 0; plan.precision < 22; ++plan.precision) {
        const auto next = static_cast<std::int32_t>(
            0.5 + largest * static_cast<double>(1 << (plan.precision + 1)));
        if (next >= (1 << 15))
            break;
    }
    plan.rows.reserve(static_cast<std::size_t>(out_size));
    for (const auto& [first, weights] : taps) {
        Taps row{first, {}};
        row.weights.reserve(weights.size());
        for (const double weight : weights) {
            const double scaled = weight * static_cast<double>(1 << plan.precision);
            row.weights.push_back(
                static_cast<std::int32_t>(scaled < 0.0 ? -0.5 + scaled : 0.5 + scaled));
        }
        plan.rows.push_back(std::move(row));
    }
    return plan;
}

void resample_row_horizontal(const std::uint8_t* src_row, const ResamplePlan& plan,
                             std::vector<std::uint8_t>& out) {
    const auto out_width = plan.rows.size();
    out.resize(out_width * 3U);
    const std::int64_t half = plan.precision > 0 ? std::int64_t{1} << (plan.precision - 1) : 0;
    for (std::size_t x = 0; x < out_width; ++x) {
        const auto& row = plan.rows[x];
        for (std::size_t c = 0; c < 3U; ++c) {
            std::int64_t sum = half;
            for (std::size_t tap = 0; tap < row.weights.size(); ++tap) {
                const auto sx =
                    static_cast<std::size_t>(static_cast<std::int64_t>(tap) + row.first);
                sum += static_cast<std::int64_t>(src_row[sx * 3U + c]) * row.weights[tap];
            }
            out[x * 3U + c] =
                static_cast<std::uint8_t>(std::clamp<std::int64_t>(sum >> plan.precision, 0, 255));
        }
    }
}

std::vector<std::uint8_t> resample_2d_streamed(const std::vector<std::uint8_t>& src,
                                               std::int32_t height, std::int32_t width,
                                               std::int32_t out_height, std::int32_t out_width) {
    const bool do_h = (out_width != width);
    const auto hplan = do_h ? build_bilinear_plan(width, out_width) : ResamplePlan{};
    const auto vplan = build_bilinear_plan(height, out_height);
    const auto out_row_elems = static_cast<std::size_t>(out_width) * 3U;
    const auto in_stride = static_cast<std::size_t>(width) * 3U;
    std::vector<std::uint8_t> out(checked_rgb_elements(out_height, out_width));
    const std::int64_t vhalf = vplan.precision > 0 ? std::int64_t{1} << (vplan.precision - 1) : 0;

    // Constant O(out_width) scratch memory regardless of vertical filter window size.
    std::vector<std::int64_t> accum(out_row_elems);
    std::vector<std::uint8_t> hrow_buf;
    for (std::int32_t y = 0; y < out_height; ++y) {
        const auto& vtaps = vplan.rows[static_cast<std::size_t>(y)];
        std::fill(accum.begin(), accum.end(), vhalf);
        for (std::size_t tap = 0; tap < vtaps.weights.size(); ++tap) {
            const auto sy = static_cast<std::int64_t>(tap) + vtaps.first;
            const auto* src_row = src.data() + static_cast<std::size_t>(sy) * in_stride;
            const std::uint8_t* hrow = src_row;
            if (do_h) {
                resample_row_horizontal(src_row, hplan, hrow_buf);
                hrow = hrow_buf.data();
            }
            const auto w = static_cast<std::int64_t>(vtaps.weights[tap]);
            for (std::size_t i = 0; i < out_row_elems; ++i)
                accum[i] += static_cast<std::int64_t>(hrow[i]) * w;
        }
        auto* dst_row = out.data() + static_cast<std::size_t>(y) * out_row_elems;
        for (std::size_t i = 0; i < out_row_elems; ++i) {
            dst_row[i] = static_cast<std::uint8_t>(
                std::clamp<std::int64_t>(accum[i] >> vplan.precision, 0, 255));
        }
    }
    return out;
}

} // namespace

void validate_preprocess_config(const PreprocessConfig& config) {
    (void)checked_rgb_elements(config.image_height, config.image_width);
    if (config.resample != kResampleBilinear)
        throw std::invalid_argument("shieldgemma2 requires bilinear resample (2)");
    if (!std::isfinite(config.rescale_factor) || config.rescale_factor <= 0.0F)
        throw std::invalid_argument("shieldgemma2 rescale_factor must be finite and positive");
    for (std::size_t c = 0; c < 3; ++c) {
        if (!std::isfinite(config.image_mean[c]))
            throw std::invalid_argument("shieldgemma2 image_mean must be finite");
        if (!std::isfinite(config.image_std[c]) || config.image_std[c] <= 0.0F ||
            !std::isfinite(1.0F / config.image_std[c])) {
            throw std::invalid_argument(
                "shieldgemma2 image_std must be finite, positive, and invertible in float32");
        }
        for (const float px : {0.0F, 255.0F}) {
            const float rescaled = px * config.rescale_factor;
            const float normalized = (rescaled - config.image_mean[c]) / config.image_std[c];
            if (!std::isfinite(normalized))
                throw std::invalid_argument("shieldgemma2 normalization overflows float32");
        }
    }
}

Rgb8Image image_view_to_rgb8(const internal::ImageView& image) {
    if (image.channels != 3 || image.data == nullptr || image.height == 0 || image.width == 0 ||
        image.height > static_cast<std::uint32_t>(kMaxImageDim) ||
        image.width > static_cast<std::uint32_t>(kMaxImageDim)) {
        throw std::invalid_argument("shieldgemma2 requires non-empty contiguous 3-channel RGB");
    }
    const auto height = static_cast<std::int32_t>(image.height);
    const auto width = static_cast<std::int32_t>(image.width);
    const auto count = checked_rgb_elements(height, width);
    // Validate format and byte_size before allocating pixel storage.
    if (image.format == internal::ImageFormat::UInt8) {
        if (image.byte_size != count)
            throw std::invalid_argument("shieldgemma2 UInt8 image byte_size does not match shape");
        Rgb8Image result{std::vector<std::uint8_t>(count), height, width};
        const auto* src = static_cast<const std::uint8_t*>(image.data);
        std::copy(src, src + count, result.pixels.begin());
        return result;
    }
    if (image.format == internal::ImageFormat::Float32) {
        if (image.byte_size != count * sizeof(float))
            throw std::invalid_argument(
                "shieldgemma2 Float32 image byte_size does not match shape");
        Rgb8Image result{std::vector<std::uint8_t>(count), height, width};
        const auto* src = static_cast<const float*>(image.data);
        for (std::size_t i = 0; i < count; ++i) {
            const float v = src[i];
            if (!std::isfinite(v) || v < 0.0F || v > 1.0F)
                throw std::invalid_argument("shieldgemma2 Float32 pixels must lie in [0, 1]");
            const auto rounded =
                static_cast<std::int32_t>(std::floor(static_cast<double>(v) * 255.0 + 0.5));
            result.pixels[i] = static_cast<std::uint8_t>(std::clamp(rounded, 0, 255));
        }
        return result;
    }
    throw std::invalid_argument("shieldgemma2 unsupported image pixel format");
}

std::vector<std::uint8_t> resize_bilinear_aa(const std::vector<std::uint8_t>& rgb,
                                             std::int32_t height, std::int32_t width,
                                             std::int32_t out_height, std::int32_t out_width) {
    const auto expected = checked_rgb_elements(height, width);
    (void)checked_rgb_elements(out_height, out_width);
    if (rgb.size() != expected)
        throw std::invalid_argument("shieldgemma2 resize input buffer size does not match shape");
    if (out_width == width && out_height == height)
        return rgb;
    if (out_height == height) {
        const auto hplan = build_bilinear_plan(width, out_width);
        const auto in_stride = static_cast<std::size_t>(width) * 3U;
        const auto out_stride = static_cast<std::size_t>(out_width) * 3U;
        std::vector<std::uint8_t> out(checked_rgb_elements(height, out_width));
        std::vector<std::uint8_t> row;
        for (std::int32_t y = 0; y < height; ++y) {
            resample_row_horizontal(rgb.data() + static_cast<std::size_t>(y) * in_stride, hplan,
                                    row);
            std::copy(row.begin(), row.end(),
                      out.begin() +
                          static_cast<std::ptrdiff_t>(static_cast<std::size_t>(y) * out_stride));
        }
        return out;
    }
    return resample_2d_streamed(rgb, height, width, out_height, out_width);
}

std::vector<float> preprocess_image(const internal::ImageView& image,
                                    const PreprocessConfig& config) {
    validate_preprocess_config(config);
    const auto rgb8 = image_view_to_rgb8(image);
    const auto resized = resize_bilinear_aa(rgb8.pixels, rgb8.height, rgb8.width,
                                            config.image_height, config.image_width);
    const auto plane = static_cast<std::size_t>(config.image_height) *
                       static_cast<std::size_t>(config.image_width);
    std::vector<float> nchw(3U * plane);
    for (std::size_t i = 0; i < plane; ++i) {
        for (std::size_t c = 0; c < 3; ++c) {
            const float rescaled = static_cast<float>(resized[i * 3U + c]) * config.rescale_factor;
            const float normalized = (rescaled - config.image_mean[c]) / config.image_std[c];
            if (!std::isfinite(normalized))
                throw std::runtime_error(
                    "shieldgemma2 image normalization produced nonfinite value");
            nchw[c * plane + i] = normalized;
        }
    }
    return nchw;
}

} // namespace trtmc::shieldgemma2
