/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
// UINT8 antialiased bilinear interpolation adapted from PyTorch v2.12.0 UpSampleKernel.cpp
// (BSD-3-Clause; see families/llama4/NOTICE) and Llama 4 tiling geometry from Transformers v5.2.0
// image_processing_llama4_fast.py (Apache 2.0; see families/llama4/NOTICE).
#include "families/llama4/runtime/preprocess.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace trtmc::llama4 {
namespace {

struct Filter {
    int first{0};
    std::vector<std::int32_t> weights;
};

// Matches PyTorch _upsample_bilinear2d_aa uint8 dynamic fixed-point precision.
std::pair<std::vector<Filter>, int> compute_bilinear_aa_filters(int src, int dst) {
    const double scale = static_cast<double>(src) / static_cast<double>(dst);
    const double support = std::max(1.0, scale);
    const double invscale = 1.0 / support;
    std::vector<std::pair<int, std::vector<double>>> raw;
    raw.reserve(static_cast<std::size_t>(dst));
    double max_w = 0.0;
    for (int i = 0; i < dst; ++i) {
        const double center = (static_cast<double>(i) + 0.5) * scale;
        const int xmin = std::max(0, static_cast<int>(center - support + 0.5));
        const int xmax = std::min(src, static_cast<int>(center + support + 0.5));
        std::vector<double> ws;
        ws.reserve(static_cast<std::size_t>(std::max(0, xmax - xmin)));
        double sum = 0.0;
        for (int j = xmin; j < xmax; ++j) {
            const double x = std::abs((static_cast<double>(j) + 0.5 - center) * invscale);
            const double w = x < 1.0 ? 1.0 - x : 0.0;
            ws.push_back(w);
            sum += w;
        }
        if (sum <= 0.0)
            throw std::runtime_error("Llama 4 bilinear filter sum must be positive");
        for (double& w : ws) {
            w /= sum;
            max_w = std::max(max_w, std::abs(w));
        }
        raw.emplace_back(xmin, std::move(ws));
    }
    int prec = 0;
    while (prec < 22) {
        const int next_val = static_cast<int>(0.5 + max_w * static_cast<double>(1 << (prec + 1)));
        if (next_val >= (1 << 15))
            break;
        ++prec;
    }
    const double scale_q = static_cast<double>(1 << prec);
    std::vector<Filter> filters;
    filters.reserve(raw.size());
    for (const auto& [xmin, ws] : raw) {
        Filter f{xmin, {}};
        f.weights.reserve(ws.size());
        for (const double w : ws)
            f.weights.push_back(static_cast<std::int32_t>(std::floor(w * scale_q + 0.5)));
        filters.push_back(std::move(f));
    }
    return {std::move(filters), prec};
}

std::vector<std::uint8_t> resize_axis_uint8(const std::vector<std::uint8_t>& input, int height,
                                            int width, int dst_size, bool horizontal) {
    const int src_size = horizontal ? width : height;
    if (src_size == dst_size)
        return input;
    constexpr int kChannels = 3;
    const auto [filters, prec] = compute_bilinear_aa_filters(src_size, dst_size);
    const int out_h = horizontal ? height : dst_size;
    const int out_w = horizontal ? dst_size : width;
    const std::size_t in_row_stride = static_cast<std::size_t>(width) * kChannels;
    const std::int64_t half = static_cast<std::int64_t>(1) << (prec - 1);
    std::vector<std::uint8_t> out(static_cast<std::size_t>(out_h) * out_w * kChannels);
    for (int y = 0; y < out_h; ++y) {
        for (int x = 0; x < out_w; ++x) {
            const auto& f = filters[static_cast<std::size_t>(horizontal ? x : y)];
            const std::size_t stride = horizontal ? kChannels : in_row_stride;
            for (int c = 0; c < kChannels; ++c) {
                const std::uint8_t* base = input.data() +
                                           (horizontal ? static_cast<std::size_t>(y) * in_row_stride
                                                       : static_cast<std::size_t>(x) * kChannels) +
                                           c;
                std::int64_t acc = half;
                for (std::size_t k = 0; k < f.weights.size(); ++k) {
                    acc += static_cast<std::int64_t>(
                               base[(static_cast<std::size_t>(f.first) + k) * stride]) *
                           f.weights[k];
                }
                const std::size_t dst_idx =
                    (static_cast<std::size_t>(y) * static_cast<std::size_t>(out_w) +
                     static_cast<std::size_t>(x)) *
                        kChannels +
                    static_cast<std::size_t>(c);
                out[dst_idx] =
                    static_cast<std::uint8_t>(std::clamp<std::int64_t>(acc >> prec, 0, 255));
            }
        }
    }
    return out;
}

std::vector<std::uint8_t> resize_bilinear_aa(const std::vector<std::uint8_t>& input, int ih, int iw,
                                             int oh, int ow) {
    auto horiz = resize_axis_uint8(input, ih, iw, ow, true);
    return resize_axis_uint8(horiz, ih, ow, oh, false);
}

std::vector<std::pair<int, int>> find_supported_resolutions(int max_patches, int tile_size) {
    struct Bucket {
        double ratio;
        std::vector<std::pair<int, int>> pairs;
    };
    std::vector<Bucket> buckets;
    for (int chunk = max_patches; chunk >= 1; --chunk) {
        std::vector<int> factors;
        for (int i = 1; i * i <= chunk; ++i) {
            if (chunk % i == 0) {
                factors.push_back(i);
                if (i != chunk / i)
                    factors.push_back(chunk / i);
            }
        }
        std::sort(factors.begin(), factors.end());
        for (const int h : factors) {
            const int w = chunk / h;
            const double ratio = static_cast<double>(h) / static_cast<double>(w);
            auto it = std::find_if(buckets.begin(), buckets.end(),
                                   [ratio](const Bucket& b) { return b.ratio == ratio; });
            if (it == buckets.end()) {
                buckets.push_back({ratio, {{h, w}}});
            } else {
                it->pairs.emplace_back(h, w);
            }
        }
    }
    std::vector<std::pair<int, int>> resolutions;
    for (const auto& bucket : buckets) {
        for (const auto& [h, w] : bucket.pairs)
            resolutions.emplace_back(h * tile_size, w * tile_size);
    }
    return resolutions;
}

std::pair<int, int> get_best_fit(int ih, int iw,
                                 const std::vector<std::pair<int, int>>& resolutions,
                                 bool resize_to_max_canvas) {
    std::vector<float> scales;
    scales.reserve(resolutions.size());
    bool has_upscale = false;
    float best_up_min = std::numeric_limits<float>::infinity();
    float best_up_max = -std::numeric_limits<float>::infinity();
    float best_down = -std::numeric_limits<float>::infinity();
    for (const auto& [th, tw] : resolutions) {
        const float sw = static_cast<float>(tw) / static_cast<float>(iw);
        const float sh = static_cast<float>(th) / static_cast<float>(ih);
        const float s = sh > sw ? sw : sh;
        scales.push_back(s);
        if (s >= 1.0F) {
            has_upscale = true;
            best_up_min = std::min(best_up_min, s);
            best_up_max = std::max(best_up_max, s);
        } else {
            best_down = std::max(best_down, s);
        }
    }
    const float selected =
        has_upscale ? (resize_to_max_canvas ? best_up_max : best_up_min) : best_down;
    std::pair<int, int> best = resolutions[0];
    std::int64_t best_area = std::numeric_limits<std::int64_t>::max();
    for (std::size_t i = 0; i < resolutions.size(); ++i) {
        if (scales[i] == selected) {
            const auto area = static_cast<std::int64_t>(resolutions[i].first) *
                              static_cast<std::int64_t>(resolutions[i].second);
            if (area < best_area) {
                best_area = area;
                best = resolutions[i];
            }
        }
    }
    return best;
}

std::pair<int, int> get_max_res_without_distortion(int ih, int iw, int th, int tw) {
    const double sw = static_cast<double>(tw) / static_cast<double>(iw);
    const double sh = static_cast<double>(th) / static_cast<double>(ih);
    if (sw < sh) {
        const int new_h = std::min(static_cast<int>(std::floor(static_cast<double>(ih) * sw)), th);
        return {std::max(new_h, 1), std::max(tw, 1)};
    }
    const int new_w = std::min(static_cast<int>(std::floor(static_cast<double>(iw) * sh)), tw);
    return {std::max(th, 1), std::max(new_w, 1)};
}

// Rescale and normalize matching Llama4ImageProcessorFast (bfloat16 arithmetic).
std::uint16_t rescale_and_normalize_pixel(std::uint8_t value, float rescale_factor, float mean,
                                          float stddev) {
    // PyTorch promotes bfloat16 tensor * Python float scalar in FP32, then rounds to BF16.
    const float x_bf16 = bf16_to_float(float_to_bf16(static_cast<float>(value)));
    const float rescaled = bf16_to_float(float_to_bf16(x_bf16 * rescale_factor));
    const float mean_bf16 = bf16_to_float(float_to_bf16(mean));
    const float std_bf16 = bf16_to_float(float_to_bf16(stddev));
    const float centered = bf16_to_float(float_to_bf16(rescaled - mean_bf16));
    return float_to_bf16(centered / std_bf16);
}

void append_tile_chw(const std::vector<std::uint8_t>& canvas, int canvas_w, int y0, int x0,
                     int tile_size, const PreprocessConfig& cfg, std::vector<std::uint16_t>& out) {
    const std::size_t base = out.size();
    const std::size_t plane = static_cast<std::size_t>(tile_size) * tile_size;
    out.resize(base + 3 * plane);
    for (int c = 0; c < 3; ++c) {
        const float mean = cfg.image_mean[static_cast<std::size_t>(c)];
        const float stddev = cfg.image_std[static_cast<std::size_t>(c)];
        for (int y = 0; y < tile_size; ++y) {
            const std::size_t row = static_cast<std::size_t>(y0 + y) * canvas_w;
            for (int x = 0; x < tile_size; ++x) {
                const std::uint8_t px = canvas[(row + static_cast<std::size_t>(x0 + x)) * 3 +
                                               static_cast<std::size_t>(c)];
                out[base + static_cast<std::size_t>(c) * plane +
                    static_cast<std::size_t>(y) * tile_size + static_cast<std::size_t>(x)] =
                    rescale_and_normalize_pixel(px, cfg.rescale_factor, mean, stddev);
            }
        }
    }
}

} // namespace

std::uint16_t float_to_bf16(float value) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    if ((bits & 0x7F800000U) == 0x7F800000U && (bits & 0x007FFFFFU) != 0U)
        return static_cast<std::uint16_t>((bits >> 16) | 0x0040U);
    const std::uint32_t lsb = (bits >> 16) & 1U;
    bits += 0x7FFFU + lsb;
    return static_cast<std::uint16_t>(bits >> 16);
}

float bf16_to_float(std::uint16_t bits) {
    const std::uint32_t wide = static_cast<std::uint32_t>(bits) << 16;
    float value = 0.0F;
    std::memcpy(&value, &wide, sizeof(value));
    return value;
}

void validate_preprocess_config(const PreprocessConfig& cfg) {
    if (cfg.tile_size <= 0 || cfg.tile_size > 2048 || cfg.max_patches <= 0 ||
        cfg.max_patches > 64 || !std::isfinite(cfg.rescale_factor) || cfg.rescale_factor <= 0.0F)
        throw std::invalid_argument("Invalid Llama 4 preprocessor configuration");
    for (int c = 0; c < 3; ++c) {
        const float mean = cfg.image_mean[static_cast<std::size_t>(c)];
        const float stddev = cfg.image_std[static_cast<std::size_t>(c)];
        if (!std::isfinite(mean) || !std::isfinite(stddev) || stddev <= 0.0F)
            throw std::invalid_argument("Invalid Llama 4 image_mean or image_std");
        const float mean_bf16 = bf16_to_float(float_to_bf16(mean));
        const float std_bf16 = bf16_to_float(float_to_bf16(stddev));
        if (!std::isfinite(mean_bf16) || !std::isfinite(std_bf16) || std_bf16 <= 0.0F)
            throw std::invalid_argument(
                "Llama 4 image_mean/image_std underflows or overflows BF16");
        for (const std::uint8_t px : {std::uint8_t{0}, std::uint8_t{255}}) {
            const std::uint16_t normed =
                rescale_and_normalize_pixel(px, cfg.rescale_factor, mean, stddev);
            if (!std::isfinite(bf16_to_float(normed)))
                throw std::invalid_argument("Llama 4 BF16 normalization yields non-finite pixel");
        }
    }
}

ImageTilingPlan plan_image_tiling(std::size_t height, std::size_t width,
                                  const PreprocessConfig& cfg) {
    validate_preprocess_config(cfg);
    constexpr std::size_t kMaxImageDim = 16384;
    if (height == 0 || width == 0 || height > kMaxImageDim || width > kMaxImageDim)
        throw std::invalid_argument("Llama 4 image dimensions exceed supported bounds");
    const int ih = static_cast<int>(height);
    const int iw = static_cast<int>(width);
    const auto resolutions = find_supported_resolutions(cfg.max_patches, cfg.tile_size);
    const auto [target_h, target_w] = get_best_fit(ih, iw, resolutions, cfg.resize_to_max_canvas);
    const int ratio_h = target_h / cfg.tile_size;
    const int ratio_w = target_w / cfg.tile_size;
    const int local_tiles = ratio_h * ratio_w;
    return ImageTilingPlan{ratio_h, ratio_w, local_tiles > 1 ? local_tiles + 1 : 1};
}

ProcessedImage preprocess_image(const float* rgb_f32, std::size_t count, std::size_t height,
                                std::size_t width, const PreprocessConfig& cfg) {
    constexpr std::size_t kChannels = 3;
    constexpr std::size_t kMaxImageDim = 16384;
    validate_preprocess_config(cfg);
    if (!rgb_f32 || height == 0 || width == 0 || height > kMaxImageDim || width > kMaxImageDim ||
        height > std::numeric_limits<std::size_t>::max() / width / kChannels ||
        count != height * width * kChannels)
        throw std::invalid_argument("Invalid Llama 4 RGB image dimensions or preprocessor config");

    std::vector<std::uint8_t> source;
    source.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        const float v = rgb_f32[i];
        if (!std::isfinite(v) || v < 0.0F || v > 1.0F)
            throw std::invalid_argument("Llama 4 expects finite RGB pixels in [0, 1]");
        source.push_back(static_cast<std::uint8_t>(std::lround(v * 255.0F)));
    }

    const int ih = static_cast<int>(height);
    const int iw = static_cast<int>(width);
    const auto resolutions = find_supported_resolutions(cfg.max_patches, cfg.tile_size);
    const auto [target_h, target_w] = get_best_fit(ih, iw, resolutions, cfg.resize_to_max_canvas);

    int fit_h = target_h;
    int fit_w = target_w;
    if (!cfg.resize_to_max_canvas) {
        fit_h = std::min(std::max(ih, cfg.tile_size), target_h);
        fit_w = std::min(std::max(iw, cfg.tile_size), target_w);
    }
    const auto [resized_h, resized_w] = get_max_res_without_distortion(ih, iw, fit_h, fit_w);
    const auto resized = resize_bilinear_aa(source, ih, iw, resized_h, resized_w);

    std::vector<std::uint8_t> padded(
        static_cast<std::size_t>(target_h) * static_cast<std::size_t>(target_w) * kChannels, 0);
    for (int y = 0; y < resized_h; ++y) {
        std::copy_n(resized.data() + static_cast<std::size_t>(y) *
                                         static_cast<std::size_t>(resized_w) * kChannels,
                    static_cast<std::size_t>(resized_w) * kChannels,
                    padded.data() + static_cast<std::size_t>(y) *
                                        static_cast<std::size_t>(target_w) * kChannels);
    }

    const int ratio_h = target_h / cfg.tile_size;
    const int ratio_w = target_w / cfg.tile_size;
    const int local_tiles = ratio_h * ratio_w;
    const int total_tiles = local_tiles > 1 ? local_tiles + 1 : 1;

    ProcessedImage result;
    result.ratio_h = ratio_h;
    result.ratio_w = ratio_w;
    result.num_tiles = total_tiles;
    result.tiles_bf16.reserve(static_cast<std::size_t>(total_tiles) * 3 * cfg.tile_size *
                              cfg.tile_size);
    for (int ty = 0; ty < ratio_h; ++ty) {
        for (int tx = 0; tx < ratio_w; ++tx) {
            append_tile_chw(padded, target_w, ty * cfg.tile_size, tx * cfg.tile_size, cfg.tile_size,
                            cfg, result.tiles_bf16);
        }
    }
    if (local_tiles > 1) {
        const auto global = resize_bilinear_aa(source, ih, iw, cfg.tile_size, cfg.tile_size);
        append_tile_chw(global, cfg.tile_size, 0, 0, cfg.tile_size, cfg, result.tiles_bf16);
    }
    return result;
}

} // namespace trtmc::llama4
