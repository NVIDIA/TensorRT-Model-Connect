/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "native_visual.h"

#include "bf16.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace trtmc::qwen4_moe {
namespace {

// Deterministic round-to-nearest-even independent of the host floating-point rounding mode.
std::int64_t round_half_even(double value) {
    const double floored = std::floor(value);
    const double frac = value - floored;
    if (frac > 0.5)
        return static_cast<std::int64_t>(floored) + 1;
    if (frac < 0.5)
        return static_cast<std::int64_t>(floored);
    const auto base = static_cast<std::int64_t>(floored);
    return (base % 2 == 0) ? base : (base + 1);
}

void validate_image(const internal::ImageView& image) {
    if (!image.data || image.height == 0 || image.width == 0 || image.channels != 3 ||
        image.height > static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max()) ||
        image.width > static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max()) ||
        (image.format != internal::ImageFormat::UInt8 &&
         image.format != internal::ImageFormat::Float32))
        throw std::invalid_argument("Qwen4-MoE visual input requires non-empty RGB8 or RGB32 data");
    const std::uint64_t pixels = static_cast<std::uint64_t>(image.height) * image.width;
    const std::size_t elem =
        image.format == internal::ImageFormat::UInt8 ? std::size_t{1} : sizeof(float);
    if (pixels > std::numeric_limits<std::size_t>::max() / 3U / elem ||
        image.byte_size != pixels * 3U * elem)
        throw std::invalid_argument("Qwen4-MoE image byte_size disagrees with dimensions");
}

double cubic_weight(double x) {
    x = std::abs(x);
    if (x < 1.0)
        return ((1.5 * x - 2.5) * x) * x + 1.0;
    if (x < 2.0)
        return ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0;
    return 0.0;
}

struct FixedTap {
    std::int32_t first{0};
    std::vector<std::int32_t> weights;
};

struct FixedFilter {
    int precision_bits{22};
    std::vector<FixedTap> taps;
};

// Match Pillow's exact 8-bit fixed-point bicubic resampling (ImagingResampleHorizontal / Vertical).
FixedFilter build_pillow_bicubic_filter(std::int32_t src_len, std::int32_t dst_len) {
    const double scale = static_cast<double>(src_len) / static_cast<double>(dst_len);
    const double filterscale = std::max(1.0, scale);
    const double support = 2.0 * filterscale;
    std::vector<std::pair<std::int32_t, std::vector<double>>> raw;
    raw.reserve(static_cast<std::size_t>(dst_len));
    double max_abs = 0.0;
    for (std::int32_t i = 0; i < dst_len; ++i) {
        const double center = scale * (static_cast<double>(i) + 0.5);
        const std::int32_t xmin =
            std::max<std::int32_t>(0, static_cast<std::int32_t>(center - support + 0.5));
        const std::int32_t xmax =
            std::min<std::int32_t>(src_len, static_cast<std::int32_t>(center + support + 0.5));
        std::vector<double> w;
        w.reserve(static_cast<std::size_t>(std::max<std::int32_t>(1, xmax - xmin)));
        double ww = 0.0;
        for (std::int32_t k = xmin; k < xmax; ++k) {
            const double val = cubic_weight((static_cast<double>(k) - center + 0.5) / filterscale);
            w.push_back(val);
            ww += val;
        }
        if (ww == 0.0) {
            raw.push_back({std::clamp(static_cast<std::int32_t>(center), 0, src_len - 1), {1.0}});
            max_abs = std::max(max_abs, 1.0);
        } else {
            for (double& val : w) {
                val /= ww;
                max_abs = std::max(max_abs, std::abs(val));
            }
            raw.push_back({xmin, std::move(w)});
        }
    }
    int precision_bits = 32 - 8 - 2; // Pillow normalize_coeffs_8bpc: start at 22 bits.
    while (precision_bits > 0) {
        const double scaled = max_abs * static_cast<double>(1LL << precision_bits);
        if (scaled < static_cast<double>(1LL << 31))
            break;
        --precision_bits;
    }
    FixedFilter filt{precision_bits, {}};
    filt.taps.reserve(raw.size());
    const double mult = static_cast<double>(1LL << precision_bits);
    for (const auto& [first, w] : raw) {
        FixedTap tap{first, {}};
        tap.weights.reserve(w.size());
        for (double val : w) {
            const double scaled = val * mult;
            // Match Pillow's C cast truncation toward zero after +/- 0.5 bias.
            tap.weights.push_back(
                static_cast<std::int32_t>(scaled < 0.0 ? scaled - 0.5 : scaled + 0.5));
        }
        filt.taps.push_back(std::move(tap));
    }
    return filt;
}

std::uint8_t clip8_shift(std::int64_t acc, int shift) noexcept {
    const std::int64_t v = acc >> shift;
    if (v <= 0)
        return 0;
    if (v >= 255)
        return 255;
    return static_cast<std::uint8_t>(v);
}

std::vector<std::uint16_t> resize_and_normalize(const NativeVisionConfig& cfg,
                                                const internal::ImageView& image,
                                                std::int32_t dst_h, std::int32_t dst_w) {
    validate_image(image);
    const auto src_h = static_cast<std::int32_t>(image.height);
    const auto src_w = static_cast<std::int32_t>(image.width);
    const std::size_t count =
        static_cast<std::size_t>(src_h) * static_cast<std::size_t>(src_w) * 3U;

    std::vector<std::uint8_t> src(count);
    if (image.format == internal::ImageFormat::UInt8) {
        std::memcpy(src.data(), image.data, count);
    } else {
        const auto* raw = static_cast<const char*>(image.data);
        for (std::size_t i = 0; i < count; ++i) {
            float v = 0.0F;
            std::memcpy(&v, raw + i * sizeof(float), sizeof(float));
            if (!std::isfinite(v) || v < 0.0F || v > 1.0F)
                throw std::invalid_argument("Qwen4-MoE float RGB pixels must be finite in [0, 1]");
            src[i] = static_cast<std::uint8_t>(
                std::clamp<std::int64_t>(round_half_even(static_cast<double>(v) * 255.0), 0, 255));
        }
    }

    const auto h_filt = build_pillow_bicubic_filter(src_w, dst_w);
    const auto v_filt = build_pillow_bicubic_filter(src_h, dst_h);

    // Horizontal pass: clip and round to uint8 between passes, matching Pillow RGB8 resize.
    const std::int64_t h_init =
        (h_filt.precision_bits > 0) ? (1LL << (h_filt.precision_bits - 1)) : 0;
    std::vector<std::uint8_t> horiz(static_cast<std::size_t>(src_h) *
                                    static_cast<std::size_t>(dst_w) * 3U);
    if (src_w == dst_w) {
        horiz = src;
    } else {
        for (std::int32_t y = 0; y < src_h; ++y) {
            for (std::int32_t x = 0; x < dst_w; ++x) {
                const auto& tap = h_filt.taps[static_cast<std::size_t>(x)];
                std::int64_t acc[3] = {h_init, h_init, h_init};
                for (std::size_t j = 0; j < tap.weights.size(); ++j) {
                    const std::size_t sx = static_cast<std::size_t>(tap.first) + j;
                    const std::size_t base =
                        (static_cast<std::size_t>(y) * static_cast<std::size_t>(src_w) + sx) * 3U;
                    const std::int64_t w = tap.weights[j];
                    acc[0] += w * static_cast<std::int64_t>(src[base + 0U]);
                    acc[1] += w * static_cast<std::int64_t>(src[base + 1U]);
                    acc[2] += w * static_cast<std::int64_t>(src[base + 2U]);
                }
                const std::size_t out_base =
                    (static_cast<std::size_t>(y) * static_cast<std::size_t>(dst_w) +
                     static_cast<std::size_t>(x)) *
                    3U;
                horiz[out_base + 0U] = clip8_shift(acc[0], h_filt.precision_bits);
                horiz[out_base + 1U] = clip8_shift(acc[1], h_filt.precision_bits);
                horiz[out_base + 2U] = clip8_shift(acc[2], h_filt.precision_bits);
            }
        }
    }

    // Vertical pass + FP32 normalization to BF16.
    const std::int64_t v_init =
        (v_filt.precision_bits > 0) ? (1LL << (v_filt.precision_bits - 1)) : 0;
    std::vector<std::uint16_t> out(static_cast<std::size_t>(dst_h) *
                                   static_cast<std::size_t>(dst_w) * 3U);
    for (std::int32_t y = 0; y < dst_h; ++y) {
        const auto& tap = v_filt.taps[static_cast<std::size_t>(y)];
        for (std::int32_t x = 0; x < dst_w; ++x) {
            std::uint8_t px[3];
            if (src_h == dst_h) {
                const std::size_t base =
                    (static_cast<std::size_t>(y) * static_cast<std::size_t>(dst_w) +
                     static_cast<std::size_t>(x)) *
                    3U;
                px[0] = horiz[base + 0U];
                px[1] = horiz[base + 1U];
                px[2] = horiz[base + 2U];
            } else {
                std::int64_t acc[3] = {v_init, v_init, v_init};
                for (std::size_t j = 0; j < tap.weights.size(); ++j) {
                    const std::size_t sy = static_cast<std::size_t>(tap.first) + j;
                    const std::size_t base =
                        (sy * static_cast<std::size_t>(dst_w) + static_cast<std::size_t>(x)) * 3U;
                    const std::int64_t w = tap.weights[j];
                    acc[0] += w * static_cast<std::int64_t>(horiz[base + 0U]);
                    acc[1] += w * static_cast<std::int64_t>(horiz[base + 1U]);
                    acc[2] += w * static_cast<std::int64_t>(horiz[base + 2U]);
                }
                px[0] = clip8_shift(acc[0], v_filt.precision_bits);
                px[1] = clip8_shift(acc[1], v_filt.precision_bits);
                px[2] = clip8_shift(acc[2], v_filt.precision_bits);
            }
            const std::size_t out_base =
                (static_cast<std::size_t>(y) * static_cast<std::size_t>(dst_w) +
                 static_cast<std::size_t>(x)) *
                3U;
            for (int c = 0; c < 3; ++c) {
                const float norm =
                    (static_cast<float>(px[c]) / 255.0F - cfg.mean[c]) / cfg.stddev[c];
                out[out_base + static_cast<std::size_t>(c)] =
                    cfg.dtype == DType::kFloat16 ? float_to_fp16(norm) : float_to_bf16(norm);
            }
        }
    }
    return out;
}

} // namespace

void NativeVisionConfig::validate() const {
    const auto side =
        static_cast<std::int32_t>(std::lround(std::sqrt(static_cast<double>(positions))));
    if ((dtype != DType::kFloat16 && dtype != DType::kBFloat16) || hidden <= 0 || patch <= 0 ||
        temporal <= 0 || merge <= 0 || positions <= 0 || side * side != positions ||
        head_dim <= 0 || head_dim % 4 != 0 || !std::isfinite(theta) || theta <= 0.0F ||
        max_tokens <= 0 || image_min_pixels <= 0 || image_max_pixels < image_min_pixels ||
        video_min_pixels <= 0 || video_max_pixels < video_min_pixels)
        throw std::invalid_argument("Invalid Qwen4-MoE native visual configuration");
    for (int c = 0; c < 3; ++c) {
        if (!std::isfinite(mean[c]) || !std::isfinite(stddev[c]) || stddev[c] <= 0.0F)
            throw std::invalid_argument("Invalid Qwen4-MoE visual normalization statistics");
    }
}

std::array<std::int32_t, 2> native_visual_size(const NativeVisionConfig& config,
                                               std::int32_t num_frames, bool video,
                                               std::int32_t height, std::int32_t width) {
    config.validate();
    if (num_frames <= 0 || height <= 0 || width <= 0)
        throw std::invalid_argument("Invalid Qwen4-MoE visual dimensions");
    const double ratio =
        static_cast<double>(std::max(height, width)) / static_cast<double>(std::min(height, width));
    if (ratio > 200.0)
        throw std::invalid_argument("Qwen4-MoE visual aspect ratio exceeds 200:1");

    const std::int64_t factor = static_cast<std::int64_t>(config.patch) * config.merge;
    const std::int64_t t_bar =
        video ? ((static_cast<std::int64_t>(num_frames) + config.temporal - 1) / config.temporal) *
                    config.temporal
              : 1;
    const std::int64_t min_pixels = video ? config.video_min_pixels : config.image_min_pixels;
    const std::int64_t max_pixels = video ? config.video_max_pixels : config.image_max_pixels;

    std::int64_t h_bar =
        std::max(factor, round_half_even(static_cast<double>(height) / factor) * factor);
    std::int64_t w_bar =
        std::max(factor, round_half_even(static_cast<double>(width) / factor) * factor);
    const double area =
        static_cast<double>(t_bar) * static_cast<double>(height) * static_cast<double>(width);
    if (t_bar * h_bar * w_bar > max_pixels) {
        const double beta = std::sqrt(area / static_cast<double>(max_pixels));
        h_bar = std::max(factor,
                         static_cast<std::int64_t>(std::floor(height / beta / factor)) * factor);
        w_bar =
            std::max(factor, static_cast<std::int64_t>(std::floor(width / beta / factor)) * factor);
    } else if (t_bar * h_bar * w_bar < min_pixels) {
        const double beta = std::sqrt(static_cast<double>(min_pixels) / area);
        h_bar = static_cast<std::int64_t>(std::ceil(height * beta / factor)) * factor;
        w_bar = static_cast<std::int64_t>(std::ceil(width * beta / factor)) * factor;
    }

    const std::int64_t groups = video ? (t_bar / config.temporal) : 1;
    const std::int64_t per_group = (h_bar / factor) * (w_bar / factor);
    if (per_group <= 0 || groups > config.max_tokens / per_group)
        throw std::invalid_argument("Qwen4-MoE resized visual exceeds bundle token budget of " +
                                    std::to_string(config.max_tokens) + " tokens");
    return {static_cast<std::int32_t>(h_bar), static_cast<std::int32_t>(w_bar)};
}

TensorMap NativeVisualInputs::tensors() {
    const std::int64_t count = static_cast<std::int64_t>(height) * width;
    return {{"patches", {patches.data(), {count, patch_width}, dtype}},
            {"rotary_angles", {rotary_angles.data(), {count, rotary_width}, DType::kFloat32}},
            {"position_indices", {position_indices.data(), {4, count}, DType::kInt32}},
            {"position_weights", {position_weights.data(), {4, count}, DType::kFloat32}}};
}

NativeVisualInputs native_visual_inputs(const NativeVisionConfig& cfg,
                                        Span<const internal::ImageView> frames, std::int32_t height,
                                        std::int32_t width) {
    cfg.validate();
    const std::int32_t factor = cfg.patch * cfg.merge;
    if (frames.empty() || frames.size() > static_cast<std::size_t>(cfg.temporal) || height <= 0 ||
        width <= 0 || height % factor != 0 || width % factor != 0 ||
        static_cast<std::int64_t>(height / factor) * (width / factor) > cfg.max_tokens)
        throw std::invalid_argument("Invalid Qwen4-MoE temporal group or resized visual grid");

    std::vector<std::vector<std::uint16_t>> pixels;
    pixels.reserve(frames.size());
    for (const auto& frame : frames) {
        if (frame.height != frames[0].height || frame.width != frames[0].width)
            throw std::invalid_argument("Qwen4-MoE video frames must have uniform dimensions");
        pixels.push_back(resize_and_normalize(cfg, frame, height, width));
    }

    NativeVisualInputs result;
    result.dtype = cfg.dtype;
    result.height = height / cfg.patch;
    result.width = width / cfg.patch;
    result.patch_width = 3 * cfg.temporal * cfg.patch * cfg.patch;
    result.rotary_width = cfg.head_dim / 2;
    const std::size_t count =
        static_cast<std::size_t>(result.height) * static_cast<std::size_t>(result.width);
    result.patches.resize(count * static_cast<std::size_t>(result.patch_width));
    result.rotary_angles.resize(count * static_cast<std::size_t>(result.rotary_width));
    result.position_indices.resize(4U * count);
    result.position_weights.resize(4U * count);

    const auto side =
        static_cast<std::int32_t>(std::lround(std::sqrt(static_cast<double>(cfg.positions))));
    std::vector<double> inv_freq(static_cast<std::size_t>(cfg.head_dim / 4));
    for (std::int32_t i = 0; i < cfg.head_dim / 4; ++i) {
        inv_freq[static_cast<std::size_t>(i)] =
            1.0 / std::pow(static_cast<double>(cfg.theta),
                           static_cast<double>(2 * i) / static_cast<double>(cfg.head_dim / 2));
    }

    std::size_t token = 0;
    for (std::int32_t by = 0; by < result.height; by += cfg.merge) {
        for (std::int32_t bx = 0; bx < result.width; bx += cfg.merge) {
            for (std::int32_t dy = 0; dy < cfg.merge; ++dy) {
                for (std::int32_t dx = 0; dx < cfg.merge; ++dx, ++token) {
                    const std::int32_t y = by + dy;
                    const std::int32_t x = bx + dx;
                    std::size_t out = token * static_cast<std::size_t>(result.patch_width);
                    for (std::int32_t ch = 0; ch < 3; ++ch) {
                        for (std::int32_t t = 0; t < cfg.temporal; ++t) {
                            const auto& frame = pixels[std::min<std::size_t>(
                                static_cast<std::size_t>(t), pixels.size() - 1U)];
                            for (std::int32_t py = 0; py < cfg.patch; ++py) {
                                const std::size_t row =
                                    static_cast<std::size_t>(y * cfg.patch + py) *
                                    static_cast<std::size_t>(width);
                                for (std::int32_t px = 0; px < cfg.patch; ++px) {
                                    const std::size_t col =
                                        static_cast<std::size_t>(x * cfg.patch + px);
                                    result.patches[out++] =
                                        frame[(row + col) * 3U + static_cast<std::size_t>(ch)];
                                }
                            }
                        }
                    }
                    const std::size_t half_rot = static_cast<std::size_t>(cfg.head_dim / 4);
                    for (std::size_t i = 0; i < half_rot; ++i) {
                        result.rotary_angles[token * static_cast<std::size_t>(result.rotary_width) +
                                             i] = static_cast<float>(y * inv_freq[i]);
                        result.rotary_angles[token * static_cast<std::size_t>(result.rotary_width) +
                                             half_rot + i] = static_cast<float>(x * inv_freq[i]);
                    }
                    const double fy = result.height == 1
                                          ? 0.0
                                          : static_cast<double>(side - 1) * y / (result.height - 1);
                    const double fx = result.width == 1
                                          ? 0.0
                                          : static_cast<double>(side - 1) * x / (result.width - 1);
                    const auto iy = static_cast<std::int32_t>(fy);
                    const auto ix = static_cast<std::int32_t>(fx);
                    const float ry = static_cast<float>(fy - iy);
                    const float rx = static_cast<float>(fx - ix);
                    for (std::int32_t k = 0; k < 4; ++k) {
                        const std::int32_t ny = std::min(iy + k / 2, side - 1);
                        const std::int32_t nx = std::min(ix + k % 2, side - 1);
                        result.position_indices[static_cast<std::size_t>(k) * count + token] =
                            ny * side + nx;
                        result.position_weights[static_cast<std::size_t>(k) * count + token] =
                            (k / 2 ? ry : 1.0F - ry) * (k % 2 ? rx : 1.0F - rx);
                    }
                }
            }
        }
    }
    return result;
}

NativeVisualEncoder::NativeVisualEncoder(std::unique_ptr<ITrtModule> module,
                                         NativeVisionConfig config)
    : module_(std::move(module)), config_(config) {
    config_.validate();
    if (!module_ || !module_->ok())
        throw std::runtime_error("Invalid Qwen4-MoE native visual engine");
    const std::int64_t unit = static_cast<std::int64_t>(config_.merge) * config_.merge;
    const std::int64_t max_patches = static_cast<std::int64_t>(config_.max_tokens) * unit;
    const std::int64_t patch_dim =
        static_cast<std::int64_t>(3) * config_.temporal * config_.patch * config_.patch;
    const auto check_in = [&](const char* name, DType dtype,
                              const std::vector<std::int64_t>& min_exp,
                              const std::vector<std::int64_t>& max_exp) {
        if (!module_->has_input(name) || module_->tensor_dtype(name) != dtype ||
            module_->input_profile_shape(name, module_->profile_idx(),
                                         ProfileShapeSelector::kMin) != min_exp ||
            module_->input_profile_shape(name, module_->profile_idx(),
                                         ProfileShapeSelector::kMax) != max_exp) {
            throw std::runtime_error(
                std::string("Qwen4-MoE visual engine input contract mismatch: ") + name);
        }
    };
    check_in("patches", config_.dtype, {unit, patch_dim}, {max_patches, patch_dim});
    check_in("rotary_angles", DType::kFloat32, {unit, config_.head_dim / 2},
             {max_patches, config_.head_dim / 2});
    check_in("position_indices", DType::kInt32, {4, unit}, {4, max_patches});
    check_in("position_weights", DType::kFloat32, {4, unit}, {4, max_patches});
    if (!module_->has_output("visual_features") ||
        module_->tensor_dtype("visual_features") != config_.dtype)
        throw std::runtime_error("Invalid Qwen4-MoE native visual engine output");
    const auto out_shape = module_->tensor_shape("visual_features");
    if (out_shape.size() != 2 || out_shape[0] < 1 || out_shape[1] != config_.hidden)
        throw std::runtime_error(
            "Qwen4-MoE visual engine output shape disagrees with runtime.json");
}

std::vector<NativeVisualGroup> NativeVisualEncoder::encode(const internal::ImageView& image,
                                                           std::int32_t remaining_tokens) {
    return encode_frames({&image, 1}, {}, false, remaining_tokens);
}

std::vector<NativeVisualGroup> NativeVisualEncoder::encode(const internal::VideoView& video,
                                                           std::int32_t remaining_tokens) {
    return encode_frames(video.frames, video.timestamps_seconds, true, remaining_tokens);
}

std::vector<NativeVisualGroup>
NativeVisualEncoder::encode_frames(Span<const internal::ImageView> frames,
                                   Span<const double> timestamps, bool video,
                                   std::int32_t remaining_tokens) {
    if (frames.empty() ||
        frames.size() > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()) ||
        (!timestamps.empty() && timestamps.size() != frames.size()))
        throw std::invalid_argument("Qwen4-MoE visual encoding requires valid frames/timestamps");
    for (std::size_t i = 0; i < frames.size(); ++i) {
        validate_image(frames[i]);
        if (frames[i].height != frames[0].height || frames[i].width != frames[0].width)
            throw std::invalid_argument("Qwen4-MoE video frames must have identical dimensions");
        if (!timestamps.empty() &&
            (!std::isfinite(timestamps[i]) || (i > 0 && timestamps[i] < timestamps[i - 1])))
            throw std::invalid_argument("Qwen4-MoE video timestamps must be finite and ordered");
    }

    const auto size = native_visual_size(config_, static_cast<std::int32_t>(frames.size()), video,
                                         static_cast<std::int32_t>(frames[0].height),
                                         static_cast<std::int32_t>(frames[0].width));
    const std::int64_t factor = static_cast<std::int64_t>(config_.patch) * config_.merge;
    const std::int64_t per_group = (size[0] / factor) * (size[1] / factor);
    const std::int64_t groups =
        1 + (static_cast<std::int64_t>(frames.size()) - 1) / config_.temporal;
    if (remaining_tokens < 0 || per_group > remaining_tokens / groups)
        throw std::invalid_argument("Qwen4-MoE media exceeds remaining visual token budget");

    std::vector<NativeVisualGroup> result;
    result.reserve(static_cast<std::size_t>(groups));
    for (std::size_t start = 0; start < frames.size();
         start += static_cast<std::size_t>(config_.temporal)) {
        const std::size_t count = std::min<std::size_t>(static_cast<std::size_t>(config_.temporal),
                                                        frames.size() - start);
        auto prepared =
            native_visual_inputs(config_, {frames.data() + start, count}, size[0], size[1]);
        TensorMap output;
        try {
            output = module_->forward(prepared.tensors());
        } catch (...) {
            try {
                module_->sync();
            } catch (...) {
            }
            throw;
        }
        const auto& features = output.at("visual_features");
        const std::int32_t h = prepared.height / config_.merge;
        const std::int32_t w = prepared.width / config_.merge;
        if (!features.data || features.dtype != config_.dtype ||
            features.shape !=
                std::vector<std::int64_t>{static_cast<std::int64_t>(h) * w, config_.hidden})
            throw std::runtime_error(
                "Qwen4-MoE visual engine output disagrees with geometry/dtype");
        const std::size_t last = start + count - 1U;
        const double ts = timestamps.empty()
                              ? (static_cast<double>(start) + static_cast<double>(last)) / 2.0
                              : (timestamps[start] + timestamps[last]) / 2.0;
        NativeVisualGroup grp{h, w, video, ts, std::vector<std::uint16_t>(features.numel())};
        std::memcpy(grp.features.data(), features.data, features.nbytes());
        result.push_back(std::move(grp));
    }
    return result;
}

} // namespace trtmc::qwen4_moe
