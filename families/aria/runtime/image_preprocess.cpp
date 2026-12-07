/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/aria/runtime/image_preprocess.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace trtmc::aria {
namespace {

constexpr int32_t kPillowPrecisionBits = 22;
constexpr int64_t kPillowScale = int64_t{1} << kPillowPrecisionBits;
constexpr int64_t kPillowRounding = int64_t{1} << (kPillowPrecisionBits - 1);
constexpr float kMaskedScore = -std::numeric_limits<float>::infinity();

struct PillowSpan {
    int32_t first{0};
    std::vector<int32_t> weights;
};

double pillow_cubic(double value) {
    constexpr double kA = -0.5;
    value = std::abs(value);
    if (value < 1.0)
        return ((kA + 2.0) * value - (kA + 3.0)) * value * value + 1.0;
    if (value < 2.0)
        return ((kA * value - 5.0 * kA) * value + 8.0 * kA) * value - 4.0 * kA;
    return 0.0;
}

std::vector<PillowSpan> make_pillow_plan(int32_t input_size, int32_t output_size) {
    const double scale = static_cast<double>(input_size) / static_cast<double>(output_size);
    const double filter_scale = std::max(scale, 1.0);
    const double support = 2.0 * filter_scale;
    const double inv_filter_scale = 1.0 / filter_scale;

    std::vector<PillowSpan> plan(static_cast<std::size_t>(output_size));
    for (int32_t out_idx = 0; out_idx < output_size; ++out_idx) {
        const double center = (static_cast<double>(out_idx) + 0.5) * scale;
        const double first_d =
            std::clamp(std::floor(center - support + 0.5), 0.0, static_cast<double>(input_size));
        const double end_d =
            std::clamp(std::floor(center + support + 0.5), 0.0, static_cast<double>(input_size));
        const auto first = static_cast<int32_t>(first_d);
        const auto end = static_cast<int32_t>(end_d);
        if (end <= first)
            throw std::runtime_error("Aria bicubic resize produced empty support");

        auto& span = plan[static_cast<std::size_t>(out_idx)];
        span.first = first;
        std::vector<double> coeffs(static_cast<std::size_t>(end - first));
        double total = 0.0;
        for (int32_t i = first; i < end; ++i) {
            const double w =
                pillow_cubic((static_cast<double>(i) - center + 0.5) * inv_filter_scale);
            coeffs[static_cast<std::size_t>(i - first)] = w;
            total += w;
        }
        if (!std::isfinite(total) || total == 0.0)
            throw std::runtime_error("Aria bicubic resize produced invalid weights");
        span.weights.reserve(coeffs.size());
        for (const double w : coeffs) {
            const double scaled = (w / total) * static_cast<double>(kPillowScale);
            if (!std::isfinite(scaled) ||
                scaled < static_cast<double>(std::numeric_limits<int32_t>::min()) ||
                scaled > static_cast<double>(std::numeric_limits<int32_t>::max())) {
                throw std::runtime_error("Aria bicubic resize coefficient overflow");
            }
            span.weights.push_back(
                static_cast<int32_t>(scaled < 0.0 ? scaled - 0.5 : scaled + 0.5));
        }
    }
    return plan;
}

uint8_t apply_span(const uint8_t* src, std::size_t stride, const PillowSpan& span) {
    int64_t sum = kPillowRounding;
    for (std::size_t i = 0; i < span.weights.size(); ++i) {
        const std::size_t idx = (static_cast<std::size_t>(span.first) + i) * stride;
        sum += static_cast<int64_t>(src[idx]) * span.weights[i];
    }
    if (sum <= 0)
        return 0;
    return static_cast<uint8_t>(std::min<int64_t>(sum >> kPillowPrecisionBits, 255));
}

std::vector<uint8_t> filter_axis(const uint8_t* src, int32_t height, int32_t width, int32_t target,
                                 bool horizontal) {
    const auto plan = make_pillow_plan(horizontal ? width : height, target);
    const auto out_h = static_cast<std::size_t>(horizontal ? height : target);
    const auto out_w = static_cast<std::size_t>(horizontal ? target : width);
    const std::size_t stride = horizontal ? 3U : 3U * static_cast<std::size_t>(width);
    if (out_h > std::numeric_limits<std::size_t>::max() / (3U * std::max<std::size_t>(1U, out_w)))
        throw std::invalid_argument("Aria resize output dimensions overflow size_t");
    std::vector<uint8_t> dst(out_h * out_w * 3U);
    for (std::size_t y = 0; y < out_h; ++y) {
        for (std::size_t x = 0; x < out_w; ++x) {
            const auto& span = plan[horizontal ? x : y];
            const std::size_t src_off =
                horizontal ? y * static_cast<std::size_t>(width) * 3U : x * 3U;
            const std::size_t dst_off = (y * out_w + x) * 3U;
            for (std::size_t c = 0; c < 3U; ++c)
                dst[dst_off + c] = apply_span(src + src_off + c, stride, span);
        }
    }
    return dst;
}

std::vector<uint8_t> resize_pillow_bicubic(const uint8_t* rgb_hwc, int32_t in_h, int32_t in_w,
                                           int32_t out_h, int32_t out_w) {
    if (in_h == out_h && in_w == out_w) {
        const std::size_t n = static_cast<std::size_t>(in_h) * static_cast<std::size_t>(in_w) * 3U;
        return std::vector<uint8_t>(rgb_hwc, rgb_hwc + n);
    }
    // Match Pillow 13.0.0 pass order (vertical first when vertical decimation dominates).
    const int64_t removed_rows = static_cast<int64_t>(in_h) - static_cast<int64_t>(out_h);
    const int64_t removed_cols = static_cast<int64_t>(in_w) - static_cast<int64_t>(out_w);
    const bool vertical_first = removed_rows > 0 && removed_rows > 2 * removed_cols;
    std::vector<uint8_t> buf;
    if (vertical_first) {
        buf = filter_axis(rgb_hwc, in_h, in_w, out_h, false);
        if (in_w != out_w)
            buf = filter_axis(buf.data(), out_h, in_w, out_w, true);
    } else {
        if (in_w != out_w) {
            buf = filter_axis(rgb_hwc, in_h, in_w, out_w, true);
            if (in_h != out_h)
                buf = filter_axis(buf.data(), in_h, out_w, out_h, false);
        } else {
            buf = filter_axis(rgb_hwc, in_h, in_w, out_h, false);
        }
    }
    return buf;
}

} // namespace

// IEEE-754 float32 -> bfloat16 (round-to-nearest-even) -> float32.
float round_to_bf16(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    if ((bits & 0x7F800000U) == 0x7F800000U)
        return value;
    const uint32_t lsb = (bits >> 16) & 1U;
    bits += 0x7FFFU + lsb;
    bits &= 0xFFFF0000U;
    float out = 0.0F;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

PreprocessedImage preprocess_image(const uint8_t* rgb_hwc, int32_t height, int32_t width,
                                   const ImageProcessorConfig& cfg) {
    if (rgb_hwc == nullptr || height <= 0 || width <= 0)
        throw std::invalid_argument("Aria image input must be non-empty RGB8");
    if (cfg.max_image_size <= 0 || cfg.min_image_size <= 0 ||
        cfg.min_image_size > cfg.max_image_size || cfg.patch_size <= 0 ||
        cfg.patches_per_side <= 0 || cfg.patch_grid_side <= 0 ||
        cfg.patch_grid_side * cfg.patch_size != cfg.max_image_size)
        throw std::invalid_argument("Aria image processor configuration is invalid");
    for (int c = 0; c < 3; ++c) {
        const float mean = cfg.mean[static_cast<std::size_t>(c)];
        const float std_val = cfg.stddev[static_cast<std::size_t>(c)];
        if (!std::isfinite(mean) || !std::isfinite(std_val) || std_val <= 0.0F)
            throw std::invalid_argument("Aria image normalization statistics are invalid");
        const float inv_std = 1.0F / std_val;
        const float lo = (0.0F - mean) * inv_std;
        const float hi = (1.0F - mean) * inv_std;
        if (!std::isfinite(inv_std) || !std::isfinite(lo) || !std::isfinite(hi) ||
            (cfg.bf16_coords &&
             (!std::isfinite(round_to_bf16(lo)) || !std::isfinite(round_to_bf16(hi)))))
            throw std::invalid_argument("Aria image normalization overflows engine dtype");
    }

    // AriaImageProcessor target size: scale longer side to max_image_size, clamp shorter side to
    // min_image_size.
    const double scale =
        static_cast<double>(cfg.max_image_size) / static_cast<double>(std::max(height, width));
    int32_t new_h = 0;
    int32_t new_w = 0;
    if (width >= height) {
        new_h =
            std::max(static_cast<int32_t>(static_cast<double>(height) * scale), cfg.min_image_size);
        new_w = cfg.max_image_size;
    } else {
        new_h = cfg.max_image_size;
        new_w =
            std::max(static_cast<int32_t>(static_cast<double>(width) * scale), cfg.min_image_size);
    }
    new_h = std::clamp(new_h, 1, cfg.max_image_size);
    new_w = std::clamp(new_w, 1, cfg.max_image_size);

    const auto resized = resize_pillow_bicubic(rgb_hwc, height, width, new_h, new_w);

    PreprocessedImage result;
    result.resized_height = new_h;
    result.resized_width = new_w;

    const int32_t side = cfg.max_image_size;
    const std::size_t plane = static_cast<std::size_t>(side) * static_cast<std::size_t>(side);
    result.pixel_values.resize(3U * plane);

    // Padded pixels have raw byte value 0 -> normalized to (0 - mean) / std.
    constexpr float kRescale = 1.0F / 255.0F;
    for (int c = 0; c < 3; ++c) {
        const float mean = cfg.mean[static_cast<std::size_t>(c)];
        const float inv_std = 1.0F / cfg.stddev[static_cast<std::size_t>(c)];
        if (!std::isfinite(inv_std))
            throw std::invalid_argument("Aria image_std reciprocal is non-finite");
        const float pad_val = (0.0F - mean) * inv_std;
        float* channel = result.pixel_values.data() + static_cast<std::size_t>(c) * plane;
        std::fill(channel, channel + plane, pad_val);
        for (int32_t y = 0; y < new_h; ++y) {
            const std::size_t row_dst =
                static_cast<std::size_t>(y) * static_cast<std::size_t>(side);
            const std::size_t row_src =
                static_cast<std::size_t>(y) * static_cast<std::size_t>(new_w) * 3U;
            for (int32_t x = 0; x < new_w; ++x) {
                const uint8_t px = resized[row_src + static_cast<std::size_t>(x) * 3U +
                                           static_cast<std::size_t>(c)];
                channel[row_dst + static_cast<std::size_t>(x)] =
                    (static_cast<float>(px) * kRescale - mean) * inv_std;
            }
        }
    }

    // Patch attention mask and bucketized 2D position IDs (Idefics3VisionEmbeddings).
    const int32_t grid = cfg.patch_grid_side;
    const std::size_t num_patches = static_cast<std::size_t>(grid) * static_cast<std::size_t>(grid);
    result.patch_attention_mask.assign(num_patches, kMaskedScore);
    result.position_ids.assign(num_patches, 0);

    const int32_t nb_h = (new_h + cfg.patch_size - 1) / cfg.patch_size;
    const int32_t nb_w = (new_w + cfg.patch_size - 1) / cfg.patch_size;
    const float step_h = 1.0F / static_cast<float>(nb_h);
    const float step_w = 1.0F / static_cast<float>(nb_w);

    // Match torch.arange(1 / N, 1.0, 1 / N, dtype=float32): N - 1 boundary points.
    const int32_t n_side = cfg.patches_per_side;
    std::vector<float> boundaries;
    boundaries.reserve(static_cast<std::size_t>(std::max(0, n_side - 1)));
    const double step_b = 1.0 / static_cast<double>(n_side);
    for (int32_t k = 1; k < n_side; ++k) {
        const float b = static_cast<float>(static_cast<double>(k) * step_b);
        if (b < 1.0F)
            boundaries.push_back(b);
    }

    auto bucket_of = [&](int32_t index, float step) -> int32_t {
        float frac = std::min(static_cast<float>(index) * step, 1.0F - 1.0e-6F);
        if (cfg.bf16_coords)
            frac = round_to_bf16(frac);
        // right=True: count of boundaries <= frac (std::upper_bound).
        const auto it = std::upper_bound(boundaries.begin(), boundaries.end(), frac);
        return static_cast<int32_t>(it - boundaries.begin());
    };

    std::vector<int32_t> bucket_h(static_cast<std::size_t>(nb_h));
    std::vector<int32_t> bucket_w(static_cast<std::size_t>(nb_w));
    for (int32_t py = 0; py < nb_h; ++py)
        bucket_h[static_cast<std::size_t>(py)] = bucket_of(py, step_h);
    for (int32_t px = 0; px < nb_w; ++px)
        bucket_w[static_cast<std::size_t>(px)] = bucket_of(px, step_w);

    for (int32_t py = 0; py < nb_h; ++py) {
        for (int32_t px = 0; px < nb_w; ++px) {
            const std::size_t idx = static_cast<std::size_t>(py) * static_cast<std::size_t>(grid) +
                                    static_cast<std::size_t>(px);
            result.patch_attention_mask[idx] = 0.0F;
            result.position_ids[idx] = bucket_h[static_cast<std::size_t>(py)] * n_side +
                                       bucket_w[static_cast<std::size_t>(px)];
        }
    }

    return result;
}

} // namespace trtmc::aria
