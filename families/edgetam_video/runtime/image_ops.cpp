/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Separable uint8 and float32 antialiased bilinear resampling adapted from PyTorch v2.12.0,
// aten/src/ATen/native/cpu/UpSampleKernel.cpp and UpSampleKernelAVXAntialias.h (BSD-3-Clause,
// derived from Pillow-SIMD Resample.c under MIT-CMU); see families/edgetam_video/NOTICE.

#include "families/edgetam_video/runtime/image_ops.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace trtmc::edgetam_video {
namespace {

struct IntTaps {
    std::int64_t first{0};
    std::vector<std::int32_t> weights;
};

struct Uint8Plan {
    std::vector<IntTaps> rows;
    std::int32_t precision{0};
};

struct FloatTaps {
    std::int32_t first{0};
    std::vector<float> weights;
};

double triangle_filter(double x) {
    x = std::abs(x);
    return x < 1.0 ? 1.0 - x : 0.0;
}

std::size_t checked_plane(std::int32_t height, std::int32_t width, const char* what) {
    if (height <= 0 || width <= 0 || height > kMaxImageDim || width > kMaxImageDim)
        throw std::invalid_argument(std::string("edgetam_video ") + what +
                                    " dimensions are out of range");
    const auto h = static_cast<std::size_t>(height);
    const auto w = static_cast<std::size_t>(width);
    if (h > kMaxFramePixels / w ||
        h > std::numeric_limits<std::size_t>::max() / w / 3U / sizeof(float))
        throw std::invalid_argument(std::string("edgetam_video ") + what + " exceeds pixel budget");
    return h * w;
}

Uint8Plan build_uint8_plan(std::int64_t in_size, std::int64_t out_size) {
    const double scale = static_cast<double>(in_size) / static_cast<double>(out_size);
    const double support = scale >= 1.0 ? scale : 1.0;
    const double inverse = scale >= 1.0 ? 1.0 / scale : 1.0;
    const auto max_taps = static_cast<std::int64_t>(std::ceil(support)) * 2 + 1;
    std::vector<std::pair<std::int64_t, std::vector<double>>> raw(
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
        raw[static_cast<std::size_t>(i)] = {first, std::move(weights)};
    }
    Uint8Plan plan;
    for (plan.precision = 0; plan.precision < 22; ++plan.precision) {
        const auto next = static_cast<std::int32_t>(
            0.5 + largest * static_cast<double>(1 << (plan.precision + 1)));
        if (next >= (1 << 15))
            break;
    }
    plan.rows.reserve(static_cast<std::size_t>(out_size));
    for (const auto& [first, weights] : raw) {
        IntTaps row{first, {}};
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

void resample_row_u8_h(const std::uint8_t* src_row, const Uint8Plan& plan,
                       std::vector<std::uint8_t>& out) {
    const auto out_w = plan.rows.size();
    out.resize(out_w * 3U);
    const std::int64_t half = plan.precision > 0 ? std::int64_t{1} << (plan.precision - 1) : 0;
    for (std::size_t x = 0; x < out_w; ++x) {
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

std::vector<FloatTaps> build_float_aa_plan(std::int32_t in_size, std::int32_t out_size) {
    const float scale = static_cast<float>(in_size) / static_cast<float>(out_size);
    const float support = scale >= 1.0F ? scale : 1.0F;
    const float invscale = scale >= 1.0F ? 1.0F / scale : 1.0F;
    std::vector<FloatTaps> plan;
    plan.reserve(static_cast<std::size_t>(out_size));
    for (std::int32_t i = 0; i < out_size; ++i) {
        const float center = scale * (static_cast<float>(i) + 0.5F);
        const std::int32_t first = std::max(static_cast<std::int32_t>(center - support + 0.5F), 0);
        const std::int32_t count =
            std::min(static_cast<std::int32_t>(center + support + 0.5F), in_size) - first;
        FloatTaps entry;
        entry.first = first;
        entry.weights.resize(static_cast<std::size_t>(std::max(count, 0)));
        float total = 0.0F;
        for (std::int32_t tap = 0; tap < count; ++tap) {
            const float dist = (static_cast<float>(tap + first) - center + 0.5F) * invscale;
            const float w = std::max(0.0F, 1.0F - std::abs(dist));
            entry.weights[static_cast<std::size_t>(tap)] = w;
            total += w;
        }
        if (total != 0.0F) {
            for (auto& w : entry.weights)
                w /= total;
        }
        plan.push_back(std::move(entry));
    }
    return plan;
}

} // namespace

bool normalization_is_finite(const PreprocessConfig& config) {
    if (config.image_size <= 0 || config.image_size > kMaxImageDim || config.image_size % 64 != 0)
        return false;
    if (!(config.rescale_factor > 0.0) || !std::isfinite(config.rescale_factor) ||
        255.0 * config.rescale_factor > static_cast<double>(std::numeric_limits<float>::max()))
        return false;
    const double inv_scale = 1.0 / config.rescale_factor;
    if (!std::isfinite(inv_scale))
        return false;
    for (std::size_t c = 0; c < 3U; ++c) {
        if (!std::isfinite(config.mean[c]) || !std::isfinite(config.std[c]) ||
            !(config.std[c] > 0.0F) || !std::isfinite(1.0F / config.std[c]))
            return false;
        const double fused_mean_d = static_cast<double>(config.mean[c]) * inv_scale;
        const double fused_std_d = static_cast<double>(config.std[c]) * inv_scale;
        if (std::fabs(fused_mean_d) > static_cast<double>(std::numeric_limits<float>::max()) ||
            std::fabs(fused_std_d) > static_cast<double>(std::numeric_limits<float>::max()))
            return false;
        const auto fused_mean = static_cast<float>(fused_mean_d);
        const auto fused_std = static_cast<float>(fused_std_d);
        if (!std::isfinite(fused_mean) || !std::isfinite(fused_std) || !(fused_std > 0.0F) ||
            !std::isfinite(1.0F / fused_std))
            return false;
        const double f32_scale_d = 255.0 * config.rescale_factor;
        const double mean_d = static_cast<double>(config.mean[c]);
        const double std_d = static_cast<double>(config.std[c]);
        for (double unit_d : {-0.25, 0.0, 1.0, 1.25}) {
            const double norm_d = (unit_d * f32_scale_d - mean_d) / std_d;
            if (!std::isfinite(norm_d) ||
                std::fabs(norm_d) > static_cast<double>(std::numeric_limits<float>::max()) ||
                !std::isfinite(static_cast<float>(norm_d)))
                return false;
        }
        for (int v = 0; v <= 255; ++v) {
            const float norm = (static_cast<float>(v) - fused_mean) / fused_std;
            if (!std::isfinite(norm))
                return false;
        }
    }
    return true;
}

void validate_preprocess_config(const PreprocessConfig& config) {
    (void)checked_plane(config.image_size, config.image_size, "preprocess target");
    if (!normalization_is_finite(config))
        throw std::invalid_argument(
            "edgetam_video preprocess configuration does not produce finite float32 pixels");
}

std::vector<std::uint8_t> image_view_to_rgb8(const internal::ImageView& image) {
    if (image.data == nullptr || image.channels != 3U)
        throw std::invalid_argument("edgetam_video requires non-empty contiguous 3-channel RGB");
    if (image.height == 0 || image.width == 0 ||
        image.height > static_cast<std::uint32_t>(kMaxImageDim) ||
        image.width > static_cast<std::uint32_t>(kMaxImageDim))
        throw std::invalid_argument("edgetam_video frame dimensions are out of range");
    const auto plane = checked_plane(static_cast<std::int32_t>(image.height),
                                     static_cast<std::int32_t>(image.width), "input frame");
    const auto count = plane * 3U;
    if (image.format == internal::ImageFormat::UInt8) {
        if (image.byte_size != count)
            throw std::invalid_argument("edgetam_video UInt8 frame byte_size mismatch");
        const auto* src = static_cast<const std::uint8_t*>(image.data);
        return {src, src + count};
    }
    if (image.format == internal::ImageFormat::Float32) {
        if (image.byte_size != count * sizeof(float))
            throw std::invalid_argument("edgetam_video Float32 frame byte_size mismatch");
        const auto* src = static_cast<const float*>(image.data);
        std::vector<std::uint8_t> out(count);
        for (std::size_t i = 0; i < count; ++i) {
            const float v = src[i];
            if (!std::isfinite(v) || v < 0.0F || v > 1.0F)
                throw std::invalid_argument(
                    "edgetam_video Float32 RGB pixels must be finite and lie in [0, 1]");
            const auto rounded =
                static_cast<std::int32_t>(std::floor(static_cast<double>(v) * 255.0 + 0.5));
            out[i] = static_cast<std::uint8_t>(std::clamp(rounded, 0, 255));
        }
        return out;
    }
    throw std::invalid_argument("edgetam_video unsupported image pixel format");
}

std::vector<std::uint8_t> resize_uint8_bilinear_aa(const std::uint8_t* rgb, std::int32_t height,
                                                   std::int32_t width, std::int32_t out_height,
                                                   std::int32_t out_width) {
    const auto in_plane = checked_plane(height, width, "source image");
    const auto out_plane = checked_plane(out_height, out_width, "resized image");
    if (rgb == nullptr)
        throw std::invalid_argument("edgetam_video source RGB buffer is null");
    if (height == out_height && width == out_width)
        return {rgb, rgb + in_plane * 3U};

    const auto in_stride = static_cast<std::size_t>(width) * 3U;
    const auto out_row_elems = static_cast<std::size_t>(out_width) * 3U;
    std::vector<std::uint8_t> out(out_plane * 3U);

    if (height == out_height) {
        const auto hplan = build_uint8_plan(width, out_width);
        std::vector<std::uint8_t> row_buf;
        for (std::int32_t y = 0; y < height; ++y) {
            resample_row_u8_h(rgb + static_cast<std::size_t>(y) * in_stride, hplan, row_buf);
            std::copy(row_buf.begin(), row_buf.end(),
                      out.begin() +
                          static_cast<std::ptrdiff_t>(static_cast<std::size_t>(y) * out_row_elems));
        }
        return out;
    }

    const bool do_h = (width != out_width);
    const auto hplan = do_h ? build_uint8_plan(width, out_width) : Uint8Plan{};
    const auto vplan = build_uint8_plan(height, out_height);
    const std::int64_t vhalf = vplan.precision > 0 ? std::int64_t{1} << (vplan.precision - 1) : 0;
    std::vector<std::int64_t> accum(out_row_elems);
    std::array<std::int64_t, 2> cached_sy{-1, -1};
    std::array<std::vector<std::uint8_t>, 2> cached_hrow;
    std::size_t cache_turn = 0U;

    for (std::int32_t y = 0; y < out_height; ++y) {
        const auto& vtaps = vplan.rows[static_cast<std::size_t>(y)];
        std::fill(accum.begin(), accum.end(), vhalf);
        for (std::size_t tap = 0; tap < vtaps.weights.size(); ++tap) {
            const auto sy = static_cast<std::int64_t>(tap) + vtaps.first;
            const auto* src_row = rgb + static_cast<std::size_t>(sy) * in_stride;
            const std::uint8_t* hrow = src_row;
            if (do_h) {
                if (cached_sy[0] == sy) {
                    hrow = cached_hrow[0].data();
                } else if (cached_sy[1] == sy) {
                    hrow = cached_hrow[1].data();
                } else {
                    const std::size_t slot = cache_turn & 1U;
                    ++cache_turn;
                    resample_row_u8_h(src_row, hplan, cached_hrow[slot]);
                    cached_sy[slot] = sy;
                    hrow = cached_hrow[slot].data();
                }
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

std::vector<float> preprocess_frame(const internal::ImageView& image,
                                    const PreprocessConfig& config) {
    validate_preprocess_config(config);
    const auto in_plane = checked_plane(static_cast<std::int32_t>(image.height),
                                        static_cast<std::int32_t>(image.width), "frame image");
    if (image.channels != 3U || image.data == nullptr)
        throw std::invalid_argument("edgetam_video requires 3-channel non-null RGB frames");

    const auto out_plane =
        static_cast<std::size_t>(config.image_size) * static_cast<std::size_t>(config.image_size);
    std::vector<float> chw(3U * out_plane);

    if (image.format == internal::ImageFormat::Float32) {
        if (image.byte_size != in_plane * 3U * sizeof(float))
            throw std::invalid_argument("edgetam_video Float32 frame byte_size mismatch");
        const auto* src = static_cast<const float*>(image.data);
        std::array<std::vector<float>, 3> ch_in{
            std::vector<float>(in_plane),
            std::vector<float>(in_plane),
            std::vector<float>(in_plane),
        };
        for (std::size_t idx = 0; idx < in_plane; ++idx) {
            for (std::size_t c = 0; c < 3U; ++c) {
                const float v = src[idx * 3U + c];
                if (!std::isfinite(v) || v < 0.0F || v > 1.0F)
                    throw std::invalid_argument(
                        "edgetam_video Float32 RGB pixels must be finite and lie in [0, 1]");
                ch_in[c][idx] = v;
            }
        }
        const double unit_scale = 255.0 * config.rescale_factor;
        for (std::size_t c = 0; c < 3U; ++c) {
            const auto resized_c = resize_float_bilinear_aa(
                ch_in[c].data(), static_cast<std::int32_t>(image.height),
                static_cast<std::int32_t>(image.width), config.image_size, config.image_size);
            const double mean_d = static_cast<double>(config.mean[c]);
            const double std_d = static_cast<double>(config.std[c]);
            float* dst_c = chw.data() + c * out_plane;
            for (std::size_t idx = 0; idx < out_plane; ++idx) {
                const double clamped_in =
                    std::clamp(static_cast<double>(resized_c[idx]), -0.25, 1.25);
                const double val_d = (clamped_in * unit_scale - mean_d) / std_d;
                if (!std::isfinite(val_d) ||
                    std::fabs(val_d) > static_cast<double>(std::numeric_limits<float>::max()))
                    throw std::runtime_error(
                        "edgetam_video float frame normalization produced non-finite value");
                const float val = static_cast<float>(val_d);
                if (!std::isfinite(val))
                    throw std::runtime_error(
                        "edgetam_video float frame normalization produced non-finite value");
                dst_c[idx] = val;
            }
        }
        return chw;
    }

    const auto rgb8 = image_view_to_rgb8(image);
    const auto resized = resize_uint8_bilinear_aa(
        rgb8.data(), static_cast<std::int32_t>(image.height),
        static_cast<std::int32_t>(image.width), config.image_size, config.image_size);
    const double inv_scale = 1.0 / config.rescale_factor;
    std::array<float, 3> fused_mean{};
    std::array<float, 3> fused_std{};
    for (std::size_t c = 0; c < 3U; ++c) {
        fused_mean[c] = static_cast<float>(static_cast<double>(config.mean[c]) * inv_scale);
        fused_std[c] = static_cast<float>(static_cast<double>(config.std[c]) * inv_scale);
    }
    for (std::size_t idx = 0; idx < out_plane; ++idx) {
        for (std::size_t c = 0; c < 3U; ++c) {
            const float val =
                (static_cast<float>(resized[idx * 3U + c]) - fused_mean[c]) / fused_std[c];
            if (!std::isfinite(val))
                throw std::runtime_error(
                    "edgetam_video frame normalization produced non-finite value");
            chw[c * out_plane + idx] = val;
        }
    }
    return chw;
}

std::vector<float> resize_float_bilinear_aa(const float* src, std::int32_t in_height,
                                            std::int32_t in_width, std::int32_t out_height,
                                            std::int32_t out_width) {
    const auto in_plane = checked_plane(in_height, in_width, "mask source");
    const auto out_plane = checked_plane(out_height, out_width, "mask target");
    if (src == nullptr)
        throw std::invalid_argument("edgetam_video float resize source is null");
    for (std::size_t i = 0; i < in_plane; ++i) {
        if (!std::isfinite(src[i]))
            throw std::invalid_argument(
                "edgetam_video float resize input contains non-finite value");
    }
    if (in_height == out_height && in_width == out_width)
        return {src, src + in_plane};

    const auto x_plan = build_float_aa_plan(in_width, out_width);
    const auto y_plan = build_float_aa_plan(in_height, out_height);

    std::size_t max_vtaps = 1U;
    for (const auto& entry : y_plan)
        max_vtaps = std::max(max_vtaps, entry.weights.size());
    const std::size_t ring_cap = max_vtaps + 1U;
    constexpr std::size_t kMaxScratchFloats = 4ULL << 20; // 16 MiB
    const bool use_ring =
        ring_cap <=
        kMaxScratchFloats / std::max<std::size_t>(static_cast<std::size_t>(out_width), 1U);
    std::vector<std::int32_t> cached_sy(use_ring ? ring_cap : 0U, -1);
    std::vector<float> ring_rows(use_ring ? ring_cap * static_cast<std::size_t>(out_width)
                                          : static_cast<std::size_t>(out_width));

    auto compute_horiz_row = [&](std::int32_t sy, float* hdst) {
        const float* row = src + static_cast<std::size_t>(sy) * static_cast<std::size_t>(in_width);
        for (std::int32_t x = 0; x < out_width; ++x) {
            const auto& xentry = x_plan[static_cast<std::size_t>(x)];
            float acc = 0.0F;
            for (std::size_t tap = 0; tap < xentry.weights.size(); ++tap)
                acc += row[static_cast<std::size_t>(xentry.first) + tap] * xentry.weights[tap];
            hdst[x] = acc;
        }
    };

    auto get_horiz_row = [&](std::int32_t sy) -> const float* {
        const std::size_t slot = static_cast<std::size_t>(sy) % ring_cap;
        float* hdst = ring_rows.data() + slot * static_cast<std::size_t>(out_width);
        if (cached_sy[slot] == sy)
            return hdst;
        compute_horiz_row(sy, hdst);
        cached_sy[slot] = sy;
        return hdst;
    };

    std::vector<float> out(out_plane);
    std::vector<const float*> tap_rows;
    if (use_ring)
        tap_rows.reserve(max_vtaps);
    for (std::int32_t y = 0; y < out_height; ++y) {
        const auto& entry = y_plan[static_cast<std::size_t>(y)];
        float* dst = out.data() + static_cast<std::size_t>(y) * static_cast<std::size_t>(out_width);
        if (use_ring) {
            tap_rows.clear();
            for (std::size_t tap = 0; tap < entry.weights.size(); ++tap)
                tap_rows.push_back(get_horiz_row(entry.first + static_cast<std::int32_t>(tap)));
            for (std::int32_t x = 0; x < out_width; ++x) {
                float acc = 0.0F;
                for (std::size_t tap = 0; tap < entry.weights.size(); ++tap)
                    acc += tap_rows[tap][x] * entry.weights[tap];
                if (!std::isfinite(acc))
                    throw std::runtime_error(
                        "edgetam_video antialiased resize produced non-finite value");
                dst[x] = acc;
            }
        } else {
            std::fill(dst, dst + out_width, 0.0F);
            for (std::size_t tap = 0; tap < entry.weights.size(); ++tap) {
                compute_horiz_row(entry.first + static_cast<std::int32_t>(tap), ring_rows.data());
                const float w = entry.weights[tap];
                for (std::int32_t x = 0; x < out_width; ++x)
                    dst[x] += ring_rows[static_cast<std::size_t>(x)] * w;
            }
            for (std::int32_t x = 0; x < out_width; ++x) {
                if (!std::isfinite(dst[x]))
                    throw std::runtime_error(
                        "edgetam_video antialiased resize produced non-finite value");
            }
        }
    }
    return out;
}

std::vector<float> resize_float_bilinear_half_pixel(const float* src, std::int32_t channels,
                                                    std::int32_t in_height, std::int32_t in_width,
                                                    std::int32_t out_height,
                                                    std::int32_t out_width) {
    if (channels <= 0)
        throw std::invalid_argument("edgetam_video bilinear resize requires positive channels");
    const auto in_plane = checked_plane(in_height, in_width, "bilinear source");
    const auto out_plane = checked_plane(out_height, out_width, "bilinear target");
    if (src == nullptr)
        throw std::invalid_argument("edgetam_video bilinear resize source is null");
    const auto ch = static_cast<std::size_t>(channels);
    if (in_plane > std::numeric_limits<std::size_t>::max() / ch ||
        out_plane > std::numeric_limits<std::size_t>::max() / ch)
        throw std::overflow_error("edgetam_video bilinear resize buffer overflow");

    const auto total_in = ch * in_plane;
    for (std::size_t i = 0; i < total_in; ++i) {
        if (!std::isfinite(src[i]))
            throw std::runtime_error("edgetam_video mask logits contain non-finite value");
    }
    if (in_height == out_height && in_width == out_width)
        return {src, src + total_in};

    struct Axis {
        std::vector<std::int32_t> low, high;
        std::vector<float> w_low, w_high;
    };
    const auto make_axis = [](std::int32_t input, std::int32_t output) {
        Axis axis;
        axis.low.reserve(static_cast<std::size_t>(output));
        axis.high.reserve(static_cast<std::size_t>(output));
        axis.w_low.reserve(static_cast<std::size_t>(output));
        axis.w_high.reserve(static_cast<std::size_t>(output));
        const float scale = static_cast<float>(input) / static_cast<float>(output);
        for (std::int32_t idx = 0; idx < output; ++idx) {
            const auto real = static_cast<float>(
                static_cast<double>(scale) * (static_cast<double>(idx) + 0.5) - 0.5);
            const float clamped = real < 0.0F ? 0.0F : real;
            const auto lo = static_cast<std::int32_t>(clamped);
            const std::int32_t hi = lo < input - 1 ? lo + 1 : input - 1;
            const float lambda = std::min(std::max(clamped - static_cast<float>(lo), 0.0F), 1.0F);
            axis.low.push_back(std::min(lo, input - 1));
            axis.high.push_back(hi);
            axis.w_high.push_back(lambda);
            axis.w_low.push_back(1.0F - lambda);
        }
        return axis;
    };
    const auto rows = make_axis(in_height, out_height);
    const auto cols = make_axis(in_width, out_width);

    std::vector<float> out(ch * out_plane);
    for (std::size_t c = 0; c < ch; ++c) {
        const float* plane_in = src + c * in_plane;
        float* plane_out = out.data() + c * out_plane;
        for (std::int32_t y = 0; y < out_height; ++y) {
            const auto y0 = static_cast<std::size_t>(rows.low[static_cast<std::size_t>(y)]) *
                            static_cast<std::size_t>(in_width);
            const auto y1 = static_cast<std::size_t>(rows.high[static_cast<std::size_t>(y)]) *
                            static_cast<std::size_t>(in_width);
            const float wy0 = rows.w_low[static_cast<std::size_t>(y)];
            const float wy1 = rows.w_high[static_cast<std::size_t>(y)];
            float* dst_row =
                plane_out + static_cast<std::size_t>(y) * static_cast<std::size_t>(out_width);
            for (std::int32_t x = 0; x < out_width; ++x) {
                const auto x0 = static_cast<std::size_t>(cols.low[static_cast<std::size_t>(x)]);
                const auto x1 = static_cast<std::size_t>(cols.high[static_cast<std::size_t>(x)]);
                const float wx0 = cols.w_low[static_cast<std::size_t>(x)];
                const float wx1 = cols.w_high[static_cast<std::size_t>(x)];
                const float top = wx0 * plane_in[y0 + x0] + wx1 * plane_in[y0 + x1];
                const float bot = wx0 * plane_in[y1 + x0] + wx1 * plane_in[y1 + x1];
                const float val = wy0 * top + wy1 * bot;
                if (!std::isfinite(val))
                    throw std::runtime_error(
                        "edgetam_video bilinear interpolation produced non-finite value");
                dst_row[x] = val;
            }
        }
    }
    return out;
}

std::vector<float> conv2d_4x4_stride4(const float* src, std::int32_t size,
                                      const std::array<float, 16>& weight, float bias) {
    if (size <= 0 || size % 4 != 0)
        throw std::invalid_argument("edgetam_video mask_downsample requires size divisible by 4");
    (void)checked_plane(size, size, "mask_downsample");
    if (src == nullptr)
        throw std::invalid_argument("edgetam_video mask_downsample source is null");
    const std::int32_t out_size = size / 4;
    std::vector<float> out(static_cast<std::size_t>(out_size) * static_cast<std::size_t>(out_size));
    for (std::int32_t oy = 0; oy < out_size; ++oy) {
        for (std::int32_t ox = 0; ox < out_size; ++ox) {
            float acc = bias;
            for (std::int32_t ky = 0; ky < 4; ++ky) {
                const float* row =
                    src + static_cast<std::size_t>(oy * 4 + ky) * static_cast<std::size_t>(size) +
                    static_cast<std::size_t>(ox * 4);
                for (std::int32_t kx = 0; kx < 4; ++kx)
                    acc += row[kx] * weight[static_cast<std::size_t>(ky * 4 + kx)];
            }
            if (!std::isfinite(acc))
                throw std::runtime_error("edgetam_video mask_downsample produced non-finite value");
            out[static_cast<std::size_t>(oy) * static_cast<std::size_t>(out_size) +
                static_cast<std::size_t>(ox)] = acc;
        }
    }
    return out;
}

} // namespace trtmc::edgetam_video
