/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/neomme/runtime/image_preprocess.h"

#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>

namespace trtmc::neomme {

namespace {

constexpr std::int32_t kWeightBits = 22;
constexpr std::int64_t kWeightScale = std::int64_t{1} << kWeightBits;
constexpr std::int64_t kWeightRound = std::int64_t{1} << (kWeightBits - 1);
constexpr std::uint64_t kMaxImagePixels = 64ULL * 1024ULL * 1024ULL;

struct ScopedRoundNearest {
    int prev;
    ScopedRoundNearest() noexcept : prev(std::fegetround()) {
        if (prev != FE_TONEAREST)
            (void)std::fesetround(FE_TONEAREST);
    }
    ~ScopedRoundNearest() {
        if (prev != FE_TONEAREST)
            (void)std::fesetround(prev);
    }
};

// Match Python round() (round-half-to-even) independently of FE_TONEAREST host rounding mode.
std::int64_t round_half_to_even(double x) {
    if (!std::isfinite(x))
        throw std::invalid_argument("neomme resize target is non-finite");
    const double fl = std::floor(x);
    const double diff = x - fl;
    std::int64_t base = static_cast<std::int64_t>(fl);
    if (diff > 0.5)
        return base + 1;
    if (diff < 0.5)
        return base;
    return (base % 2 == 0) ? base : (base + 1);
}

struct TapSpan {
    std::int32_t first{0};
    std::vector<std::int32_t> weights;
};

std::vector<TapSpan> build_bilinear_aa_plan(std::int32_t in_size, std::int32_t out_size) {
    const double scale = static_cast<double>(in_size) / static_cast<double>(out_size);
    if (scale > 4096.0)
        throw std::invalid_argument("neomme image aspect/downscale ratio exceeds 4096x");
    const double support = std::max(scale, 1.0);
    const double inv_support = 1.0 / support;
    std::vector<TapSpan> spans(static_cast<std::size_t>(out_size));

    for (std::int32_t i = 0; i < out_size; ++i) {
        const double center = (static_cast<double>(i) + 0.5) * scale;
        const auto first = std::clamp<std::int64_t>(
            static_cast<std::int64_t>(std::floor(center - support + 0.5)), 0, in_size);
        const auto end = std::clamp<std::int64_t>(
            static_cast<std::int64_t>(std::floor(center + support + 0.5)), 0, in_size);
        if (end <= first)
            throw std::runtime_error("neomme bilinear resize produced empty tap window");

        double sum = 0.0;
        for (std::int64_t j = first; j < end; ++j) {
            const double dist = std::abs((static_cast<double>(j) - center + 0.5) * inv_support);
            sum += (dist < 1.0) ? (1.0 - dist) : 0.0;
        }
        if (!std::isfinite(sum) || sum <= 0.0)
            throw std::runtime_error("neomme bilinear resize produced invalid tap weights");

        auto& span = spans[static_cast<std::size_t>(i)];
        span.first = static_cast<std::int32_t>(first);
        span.weights.reserve(static_cast<std::size_t>(end - first));
        const double norm_scale = static_cast<double>(kWeightScale) / sum;
        for (std::int64_t j = first; j < end; ++j) {
            const double dist = std::abs((static_cast<double>(j) - center + 0.5) * inv_support);
            const double w = (dist < 1.0) ? (1.0 - dist) : 0.0;
            const double scaled = w * norm_scale;
            const auto fixed = static_cast<std::int32_t>(scaled < 0.0 ? std::ceil(scaled - 0.5)
                                                                      : std::floor(scaled + 0.5));
            span.weights.push_back(fixed);
        }
    }
    return spans;
}

// Separable 22-bit fixed-point bilinear antialias resize on CHW uint8 (width pass then height
// pass).
std::vector<std::uint8_t> resize_chw_bilinear_aa(const std::vector<std::uint8_t>& src_chw,
                                                 std::int32_t in_h, std::int32_t in_w,
                                                 std::int32_t out_h, std::int32_t out_w) {
    std::vector<std::uint8_t> cur = src_chw;
    std::int32_t cur_w = in_w;

    if (in_w != out_w) {
        const auto w_plan = build_bilinear_aa_plan(in_w, out_w);
        std::vector<std::uint8_t> tmp(3U * static_cast<std::size_t>(in_h) * out_w);
        for (std::size_t c = 0; c < 3U; ++c) {
            for (std::int32_t y = 0; y < in_h; ++y) {
                const auto* row = cur.data() + (c * static_cast<std::size_t>(in_h) + y) * cur_w;
                auto* dst = tmp.data() + (c * static_cast<std::size_t>(in_h) + y) * out_w;
                for (std::int32_t ox = 0; ox < out_w; ++ox) {
                    const auto& span = w_plan[static_cast<std::size_t>(ox)];
                    std::int64_t acc = kWeightRound;
                    for (std::size_t k = 0; k < span.weights.size(); ++k) {
                        acc += static_cast<std::int64_t>(
                                   row[span.first + static_cast<std::int32_t>(k)]) *
                               span.weights[k];
                    }
                    dst[ox] = static_cast<std::uint8_t>(
                        std::clamp<std::int64_t>(acc >> kWeightBits, 0, 255));
                }
            }
        }
        cur = std::move(tmp);
        cur_w = out_w;
    }

    if (in_h != out_h) {
        const auto h_plan = build_bilinear_aa_plan(in_h, out_h);
        std::vector<std::uint8_t> tmp(3U * static_cast<std::size_t>(out_h) * cur_w);
        for (std::size_t c = 0; c < 3U; ++c) {
            const auto* plane_in = cur.data() + c * static_cast<std::size_t>(in_h) * cur_w;
            auto* plane_out = tmp.data() + c * static_cast<std::size_t>(out_h) * cur_w;
            for (std::int32_t oy = 0; oy < out_h; ++oy) {
                const auto& span = h_plan[static_cast<std::size_t>(oy)];
                auto* dst = plane_out + static_cast<std::size_t>(oy) * cur_w;
                for (std::int32_t x = 0; x < cur_w; ++x) {
                    std::int64_t acc = kWeightRound;
                    for (std::size_t k = 0; k < span.weights.size(); ++k) {
                        const auto sy = span.first + static_cast<std::int32_t>(k);
                        acc += static_cast<std::int64_t>(
                                   plane_in[static_cast<std::size_t>(sy) * cur_w + x]) *
                               span.weights[k];
                    }
                    dst[x] = static_cast<std::uint8_t>(
                        std::clamp<std::int64_t>(acc >> kWeightBits, 0, 255));
                }
            }
        }
        cur = std::move(tmp);
    }

    return cur;
}

} // namespace

void validate_preprocess_config(const PreprocessConfig& config) {
    const ScopedRoundNearest round_guard{};
    if (config.patch_size <= 0 || config.patch_size > 256)
        throw std::invalid_argument("neomme patch_size must be in [1, 256]");
    if (config.do_resize && config.resample != 2)
        throw std::invalid_argument("neomme supports bilinear resample=2 only");
    if (!std::isfinite(config.rescale_factor) ||
        (config.do_rescale && config.rescale_factor <= 0.0))
        throw std::invalid_argument("neomme rescale_factor must be finite and positive");
    if (config.max_side.has_value() && *config.max_side <= 0)
        throw std::invalid_argument("neomme max_side must be positive");
    if (config.min_pixels.has_value() != config.max_pixels.has_value())
        throw std::invalid_argument("neomme min_pixels and max_pixels must be set together");
    if (config.min_pixels.has_value() && (*config.min_pixels <= 0 || *config.max_pixels <= 0 ||
                                          *config.min_pixels > *config.max_pixels)) {
        throw std::invalid_argument("neomme pixel area bounds are invalid");
    }

    for (std::size_t c = 0; c < 3U; ++c) {
        const float mean = config.image_mean[c];
        const float std_v = config.image_std[c];
        if (!std::isfinite(mean) || !std::isfinite(std_v) || std_v <= 0.0F)
            throw std::invalid_argument("neomme image_mean/image_std must be finite with std > 0");
        if (config.do_rescale && config.do_normalize) {
            const float inv_rescale = static_cast<float>(1.0 / config.rescale_factor);
            const float eff_mean = mean * inv_rescale;
            const float eff_std = std_v * inv_rescale;
            if (!std::isfinite(eff_mean) || !std::isfinite(eff_std) || eff_std <= 0.0F)
                throw std::invalid_argument("neomme fused float32 mean/std is non-finite");
            const float lo = (0.0F - eff_mean) / eff_std;
            const float hi = (255.0F - eff_mean) / eff_std;
            if (!std::isfinite(lo) || !std::isfinite(hi) || lo == hi)
                throw std::invalid_argument("neomme fused normalization collapses or overflows");
        } else if (config.do_normalize) {
            const float lo = (0.0F - mean) / std_v;
            const float hi = (255.0F - mean) / std_v;
            if (!std::isfinite(lo) || !std::isfinite(hi) || lo == hi)
                throw std::invalid_argument("neomme normalization collapses or overflows");
        } else if (config.do_rescale) {
            const float hi = 255.0F * static_cast<float>(config.rescale_factor);
            if (!std::isfinite(hi) || hi <= 0.0F)
                throw std::invalid_argument("neomme rescaling overflows or underflows");
        }
    }
}

std::pair<std::int32_t, std::int32_t>
get_resize_output_size(std::int32_t height, std::int32_t width, const PreprocessConfig& config) {
    if (height <= 0 || width <= 0)
        throw std::invalid_argument("neomme image dimensions must be positive");
    if (!config.do_resize)
        return {height, width};

    const ScopedRoundNearest round_guard{};

    const double area = static_cast<double>(height) * static_cast<double>(width);
    double scale = (config.min_pixels.has_value() && area < static_cast<double>(*config.min_pixels))
                       ? std::sqrt(static_cast<double>(*config.min_pixels) / area)
                       : 1.0;
    if (config.max_side.has_value()) {
        scale = std::min(scale, static_cast<double>(*config.max_side) /
                                    static_cast<double>(std::max(height, width)));
    }
    if (config.max_pixels.has_value()) {
        scale = std::min(scale, std::sqrt(static_cast<double>(*config.max_pixels) / area));
    }
    if (scale == 1.0)
        return {height, width};

    // Match NeoMMEImageProcessor.get_resize_output_size IEEE-754 float64 operation order
    // (compiled with -ffp-contract=off on neomme_image_preprocess_obj), e.g. 171 * (193 / 342)
    // = 96.50000000000001 -> 97.
    std::int64_t rh = std::max<std::int64_t>(1, round_half_to_even(height * scale));
    std::int64_t rw = std::max<std::int64_t>(1, round_half_to_even(width * scale));

    const auto exceeds_cap = [&](std::int64_t h, std::int64_t w) {
        const bool side_exceeds = config.max_side.has_value() &&
                                  std::max(h, w) > static_cast<std::int64_t>(*config.max_side);
        const bool area_exceeds =
            config.max_pixels.has_value() &&
            h > static_cast<std::int64_t>(*config.max_pixels) / std::max<std::int64_t>(1, w);
        return side_exceeds || area_exceeds;
    };

    if (exceeds_cap(rh, rw)) {
        rh = std::max<std::int64_t>(1, static_cast<std::int64_t>(std::floor(height * scale)));
        rw = std::max<std::int64_t>(1, static_cast<std::int64_t>(std::floor(width * scale)));
        if (config.max_pixels.has_value() &&
            rh > static_cast<std::int64_t>(*config.max_pixels) / rw) {
            if (rh >= rw)
                rh = std::max<std::int64_t>(1, static_cast<std::int64_t>(*config.max_pixels) / rw);
            else
                rw = std::max<std::int64_t>(1, static_cast<std::int64_t>(*config.max_pixels) / rh);
        }
        return {static_cast<std::int32_t>(rh), static_cast<std::int32_t>(rw)};
    }

    if (config.min_pixels.has_value() && area < static_cast<double>(*config.min_pixels)) {
        if (rh * rw >= static_cast<std::int64_t>(*config.min_pixels))
            return {static_cast<std::int32_t>(rh), static_cast<std::int32_t>(rw)};
        const std::int64_t ch =
            std::max<std::int64_t>(1, static_cast<std::int64_t>(std::ceil(height * scale)));
        const std::int64_t cw =
            std::max<std::int64_t>(1, static_cast<std::int64_t>(std::ceil(width * scale)));
        if (!exceeds_cap(ch, cw))
            return {static_cast<std::int32_t>(ch), static_cast<std::int32_t>(cw)};
    }

    return {static_cast<std::int32_t>(rh), static_cast<std::int32_t>(rw)};
}

PatchFootprint compute_patch_footprint(std::int32_t row, std::int32_t col, std::int32_t patch_size,
                                       std::int32_t resized_height, std::int32_t resized_width) {
    const ScopedRoundNearest round_guard{};
    const double inv_w = 1.0 / static_cast<double>(resized_width);
    const double inv_h = 1.0 / static_cast<double>(resized_height);
    const double x0 = std::clamp(static_cast<double>(col) * patch_size * inv_w, 0.0, 1.0);
    const double x1 = std::clamp(static_cast<double>(col + 1) * patch_size * inv_w, 0.0, 1.0);
    const double y0 = std::clamp(static_cast<double>(row) * patch_size * inv_h, 0.0, 1.0);
    const double y1 = std::clamp(static_cast<double>(row + 1) * patch_size * inv_h, 0.0, 1.0);
    return {static_cast<float>(x0), static_cast<float>(y0), static_cast<float>(x1),
            static_cast<float>(y1)};
}

PreprocessedImage preprocess_neomme_image(const float* rgb_f32, std::int32_t height,
                                          std::int32_t width, const PreprocessConfig& config,
                                          std::int32_t max_patches,
                                          std::int32_t max_sequence_length) {
    if (rgb_f32 == nullptr || height <= 0 || width <= 0)
        throw std::invalid_argument("neomme source image must be non-empty");
    validate_preprocess_config(config);

    if (static_cast<std::uint64_t>(height) > kMaxImagePixels / static_cast<std::uint64_t>(width))
        throw std::invalid_argument("neomme source image exceeds pixel budget");

    const auto [resized_h, resized_w] = get_resize_output_size(height, width, config);
    if (static_cast<std::uint64_t>(resized_h) >
        kMaxImagePixels / static_cast<std::uint64_t>(resized_w)) {
        throw std::invalid_argument("neomme resized image exceeds pixel budget");
    }

    const std::int64_t ps = config.patch_size;
    const std::int64_t grid_h = (static_cast<std::int64_t>(resized_h) + ps - 1) / ps;
    const std::int64_t grid_w = (static_cast<std::int64_t>(resized_w) + ps - 1) / ps;
    if (grid_h <= 0 || grid_w <= 0 || grid_h > max_patches / grid_w)
        throw std::invalid_argument("neomme image patch grid exceeds engine max_patches");
    const std::int64_t seq_tokens = 2 + grid_h * (grid_w + 1);
    if (seq_tokens > max_sequence_length)
        throw std::invalid_argument(
            "neomme image token sequence exceeds engine max_sequence_length");

    const ScopedRoundNearest round_guard{};
    // Convert HWC float32 [0, 1] input to CHW uint8 [0, 255].
    const std::size_t src_plane =
        static_cast<std::size_t>(height) * static_cast<std::size_t>(width);
    std::vector<std::uint8_t> chw_u8(3U * src_plane);
    for (std::size_t idx = 0; idx < src_plane; ++idx) {
        for (std::size_t c = 0; c < 3U; ++c) {
            const float val = rgb_f32[idx * 3U + c];
            if (!std::isfinite(val) || val < 0.0F || val > 1.0F)
                throw std::invalid_argument("neomme expects finite RGB float32 pixels in [0, 1]");
            const auto rounded = static_cast<long>(std::floor(val * 255.0F + 0.5F));
            chw_u8[c * src_plane + idx] =
                static_cast<std::uint8_t>(std::clamp<long>(rounded, 0L, 255L));
        }
    }

    if (resized_h != height || resized_w != width) {
        chw_u8 = resize_chw_bilinear_aa(chw_u8, height, width, resized_h, resized_w);
    }

    // Pad bottom and right with zeros to whole patch grid before fused rescale+normalize,
    // matching NeoMMEImageProcessor._preprocess (TorchvisionBackend).
    std::array<float, 3> eff_mean = config.image_mean;
    std::array<float, 3> eff_std = config.image_std;
    if (config.do_rescale && config.do_normalize) {
        const float inv_rescale = static_cast<float>(1.0 / config.rescale_factor);
        for (std::size_t c = 0; c < 3U; ++c) {
            eff_mean[c] = config.image_mean[c] * inv_rescale;
            eff_std[c] = config.image_std[c] * inv_rescale;
        }
    }
    const float rescale_f = static_cast<float>(config.rescale_factor);

    const auto num_patches = static_cast<std::size_t>(grid_h * grid_w);
    const auto patch_dim = static_cast<std::size_t>(3 * ps * ps);
    constexpr std::size_t kMaxPatchFloats = 64ULL * 1024ULL * 1024ULL;
    if (num_patches > kMaxPatchFloats / patch_dim)
        throw std::invalid_argument("neomme padded image patches exceed memory budget");
    std::vector<float> patches(num_patches * patch_dim);

    const std::size_t res_plane =
        static_cast<std::size_t>(resized_h) * static_cast<std::size_t>(resized_w);
    // Patch layout from convert_image_to_patches:
    // permute(0, 2[gh], 4[gw], 3[py], 5[px], 1[channel]) -> row-major patches, each (py, px, c).
    for (std::int64_t gr = 0; gr < grid_h; ++gr) {
        for (std::int64_t gc = 0; gc < grid_w; ++gc) {
            float* dst_patch =
                patches.data() + static_cast<std::size_t>(gr * grid_w + gc) * patch_dim;
            for (std::int64_t py = 0; py < ps; ++py) {
                const std::int64_t y = gr * ps + py;
                for (std::int64_t px = 0; px < ps; ++px) {
                    const std::int64_t x = gc * ps + px;
                    const bool in_bounds = (y < resized_h) && (x < resized_w);
                    for (std::size_t c = 0; c < 3U; ++c) {
                        const float raw_u8 =
                            in_bounds ? static_cast<float>(
                                            chw_u8[c * res_plane +
                                                   static_cast<std::size_t>(y) * resized_w +
                                                   static_cast<std::size_t>(x)])
                                      : 0.0F;
                        float out_v = raw_u8;
                        if (config.do_normalize) {
                            out_v = (raw_u8 - eff_mean[c]) / eff_std[c];
                        } else if (config.do_rescale) {
                            out_v = raw_u8 * rescale_f;
                        }
                        if (!std::isfinite(out_v))
                            throw std::runtime_error(
                                "neomme preprocessing produced non-finite pixel");
                        dst_patch[static_cast<std::size_t>((py * ps + px) * 3) + c] = out_v;
                    }
                }
            }
        }
    }

    return PreprocessedImage{
        std::move(patches),
        static_cast<std::int32_t>(grid_h),
        static_cast<std::int32_t>(grid_w),
        resized_h,
        resized_w,
    };
}

} // namespace trtmc::neomme
