/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/prompt_depth_anything/runtime/image_preprocess.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace trtmc::prompt_depth_anything {

namespace {

// Pillow's resampler, reproduced coefficient for coefficient. The reference
// processor resamples with PIL, and a float resize or a differently
// normalised kernel lands a few least-significant bits away on every pixel.
//
// Both bilinear and bicubic filters use Pillow's integer rounding.
constexpr std::int32_t kPillowPrecisionBits = 22;
constexpr std::int64_t kPillowScale = std::int64_t{1} << kPillowPrecisionBits;
constexpr std::int64_t kPillowRounding = std::int64_t{1} << (kPillowPrecisionBits - 1);

struct PillowSpan {
    std::int32_t first{0};
    std::vector<std::int32_t> weights;
};

double pillow_bilinear(double value) {
    value = std::abs(value);
    return value < 1.0 ? 1.0 - value : 0.0;
}

double pillow_bicubic(double value) {
    constexpr double kA = -0.5;
    value = std::abs(value);
    if (value < 1.0)
        return ((kA + 2.0) * value - (kA + 3.0)) * value * value + 1.0;
    if (value < 2.0)
        return ((kA * value - 5.0 * kA) * value + 8.0 * kA) * value - 4.0 * kA;
    return 0.0;
}

double filter_support(PromptDepthAnythingResample resample) {
    return resample == PromptDepthAnythingResample::kBicubic ? 2.0 : 1.0;
}

double apply_filter(PromptDepthAnythingResample resample, double value) {
    return resample == PromptDepthAnythingResample::kBicubic ? pillow_bicubic(value)
                                                             : pillow_bilinear(value);
}

std::vector<PillowSpan> make_pillow_plan(std::int32_t input_size, std::int32_t output_size,
                                         PromptDepthAnythingResample resample) {
    const double scale = static_cast<double>(input_size) / output_size;
    const double filter_scale = std::max(scale, 1.0);
    const double support = filter_support(resample) * filter_scale;
    const double inverse_filter_scale = 1.0 / filter_scale;
    std::vector<PillowSpan> plan(static_cast<std::size_t>(output_size));
    for (std::int32_t output_index = 0; output_index < output_size; ++output_index) {
        const double center = (static_cast<double>(output_index) + 0.5) * scale;
        const auto first =
            std::max<std::int32_t>(0, static_cast<std::int32_t>(center - support + 0.5));
        const auto end =
            std::min<std::int32_t>(input_size, static_cast<std::int32_t>(center + support + 0.5));
        if (end <= first)
            throw std::runtime_error("prompt_depth_anything Pillow resize produced empty support");

        auto& span = plan[static_cast<std::size_t>(output_index)];
        span.first = first;
        std::vector<double> floating(static_cast<std::size_t>(end - first));
        double total = 0.0;
        for (std::int32_t index = first; index < end; ++index) {
            const double weight = apply_filter(
                resample, (static_cast<double>(index) - center + 0.5) * inverse_filter_scale);
            floating[static_cast<std::size_t>(index - first)] = weight;
            total += weight;
        }
        if (!std::isfinite(total) || total == 0.0)
            throw std::runtime_error(
                "prompt_depth_anything Pillow resize has invalid coefficients");
        span.weights.reserve(floating.size());
        for (double weight : floating) {
            const double scaled = weight / total * static_cast<double>(kPillowScale);
            if (!std::isfinite(scaled) ||
                scaled < static_cast<double>(std::numeric_limits<std::int32_t>::min()) ||
                scaled > static_cast<double>(std::numeric_limits<std::int32_t>::max())) {
                throw std::runtime_error(
                    "prompt_depth_anything Pillow resize coefficient overflowed");
            }
            span.weights.push_back(
                static_cast<std::int32_t>(scaled < 0.0 ? scaled - 0.5 : scaled + 0.5));
        }
    }
    return plan;
}

std::uint8_t apply_pillow_span(const std::uint8_t* source, std::int32_t stride,
                               const PillowSpan& span) {
    std::int64_t sum = kPillowRounding;
    for (std::size_t index = 0; index < span.weights.size(); ++index) {
        sum += static_cast<std::int64_t>(
                   source[(span.first + static_cast<std::int32_t>(index)) * stride]) *
               span.weights[index];
    }
    if (sum <= 0)
        return 0;
    return static_cast<std::uint8_t>(std::min<std::int64_t>(sum >> kPillowPrecisionBits, 255));
}

std::vector<float> resize_pillow(const float* source, std::int32_t input_h, std::int32_t input_w,
                                 std::int32_t output_h, std::int32_t output_w,
                                 PromptDepthAnythingResample resample) {
    std::vector<std::uint8_t> input(static_cast<std::size_t>(input_h) * input_w * 3U);
    std::transform(source, source + input.size(), input.begin(), [](float value) {
        if (!std::isfinite(value))
            throw std::invalid_argument("prompt_depth_anything source pixels must be finite");
        return static_cast<std::uint8_t>(std::lround(std::clamp(value, 0.0F, 1.0F) * 255.0F));
    });

    const auto horizontal_plan = make_pillow_plan(input_w, output_w, resample);
    std::vector<std::uint8_t> horizontal(static_cast<std::size_t>(input_h) * output_w * 3U);
    for (std::int32_t y = 0; y < input_h; ++y) {
        for (std::int32_t x = 0; x < output_w; ++x) {
            const auto& span = horizontal_plan[static_cast<std::size_t>(x)];
            for (std::int32_t channel = 0; channel < 3; ++channel) {
                const auto source_offset = static_cast<std::size_t>(y) * input_w * 3U + channel;
                const auto target = (static_cast<std::size_t>(y) * output_w + x) * 3U + channel;
                horizontal[target] = apply_pillow_span(input.data() + source_offset, 3, span);
            }
        }
    }

    const auto vertical_plan = make_pillow_plan(input_h, output_h, resample);
    std::vector<float> output(static_cast<std::size_t>(output_h) * output_w * 3U);
    for (std::int32_t y = 0; y < output_h; ++y) {
        const auto& span = vertical_plan[static_cast<std::size_t>(y)];
        for (std::int32_t x = 0; x < output_w; ++x) {
            for (std::int32_t channel = 0; channel < 3; ++channel) {
                const auto source_offset = static_cast<std::size_t>(x) * 3U + channel;
                const auto target = (static_cast<std::size_t>(y) * output_w + x) * 3U + channel;
                output[target] = static_cast<float>(apply_pillow_span(
                                     horizontal.data() + source_offset, output_w * 3, span)) /
                                 255.0F;
            }
        }
    }
    return output;
}

} // namespace

void validate_preprocess_config(const PromptDepthAnythingPreprocessConfig& config) {
    if (config.input_image_h <= 0 || config.input_image_h != config.input_image_w ||
        config.image_mean != std::vector<float>{0.485F, 0.456F, 0.406F} ||
        config.image_std != std::vector<float>{0.229F, 0.224F, 0.225F})
        throw std::invalid_argument("prompt_depth_anything requires its square ImageNet processor");
}

std::vector<float>
preprocess_prompt_depth_anything_image(const float* pixels, std::int32_t height, std::int32_t width,
                                       const PromptDepthAnythingPreprocessConfig& config) {
    if (!pixels || height <= 0 || height != width ||
        width > std::numeric_limits<std::int32_t>::max() / 3)
        throw std::invalid_argument("prompt_depth_anything supports non-empty square RGB images");
    validate_preprocess_config(config);
    const auto plane = static_cast<std::size_t>(config.input_image_h) * config.input_image_w;
    std::vector<float> output(3 * plane);
    if (height == config.input_image_h && width == config.input_image_w) {
        // At identity resolution Pillow's bicubic filter has unit weight at distance 0 and zero at
        // integer offsets, so it reduces exactly to uint8 quantization followed by normalization.
        const float inv_std[3] = {
            1.0F / config.image_std[0],
            1.0F / config.image_std[1],
            1.0F / config.image_std[2],
        };
        const float mean[3] = {config.image_mean[0], config.image_mean[1], config.image_mean[2]};
        for (std::size_t index = 0; index < plane; ++index) {
            for (std::size_t channel = 0; channel < 3; ++channel) {
                const float value = pixels[index * 3 + channel];
                if (!std::isfinite(value))
                    throw std::invalid_argument(
                        "prompt_depth_anything source pixels must be finite");
                const float quantized =
                    static_cast<float>(std::lround(std::clamp(value, 0.0F, 1.0F) * 255.0F)) /
                    255.0F;
                output[channel * plane + index] = (quantized - mean[channel]) * inv_std[channel];
            }
        }
        return output;
    }
    const auto resized = resize_pillow(pixels, height, width, config.input_image_h,
                                       config.input_image_w, PromptDepthAnythingResample::kBicubic);
    for (std::size_t index = 0; index < plane; ++index)
        for (std::size_t channel = 0; channel < 3; ++channel)
            output[channel * plane + index] =
                (resized[index * 3 + channel] - config.image_mean[channel]) /
                config.image_std[channel];
    return output;
}

std::vector<float> resize_prompt_depth(const float* input, std::int32_t source_h,
                                       std::int32_t source_w, std::int32_t height,
                                       std::int32_t width) {
    if (!input || source_h <= 0 || source_w <= 0 || height <= 0 || width <= 0)
        throw std::invalid_argument("prompt_depth_anything requires non-empty depth maps");
    const auto out_size = static_cast<std::size_t>(height) * width;
    if (source_h == height && source_w == width)
        return std::vector<float>(input, input + out_size);
    // PyTorch floating bicubic uses a=-0.75 and half-pixel coordinates.
    // Edge taps clamp independently; coefficients are not renormalized.
    const auto cubic = [](float x) {
        constexpr float a = -0.75F;
        x = std::abs(x);
        if (x <= 1.0F)
            return ((a + 2.0F) * x - (a + 3.0F)) * x * x + 1.0F;
        return ((a * x - 5.0F * a) * x + 8.0F * a) * x - 4.0F * a;
    };
    struct Tap4 {
        std::int32_t idx[4];
        float w[4];
    };
    const auto build_taps = [&](std::int32_t src_n, std::int32_t dst_n) {
        std::vector<Tap4> taps(static_cast<std::size_t>(dst_n));
        for (std::int32_t i = 0; i < dst_n; ++i) {
            const float p =
                static_cast<float>(static_cast<double>(src_n) / dst_n * (i + 0.5) - 0.5);
            const auto base = static_cast<std::int32_t>(std::floor(p));
            for (std::int32_t d = -1; d <= 2; ++d) {
                taps[static_cast<std::size_t>(i)].idx[d + 1] = std::clamp(base + d, 0, src_n - 1);
                taps[static_cast<std::size_t>(i)].w[d + 1] =
                    cubic(p - static_cast<float>(base + d));
            }
        }
        return taps;
    };
    const auto x_taps = build_taps(source_w, width);
    const auto y_taps = build_taps(source_h, height);
    std::vector<std::uint8_t> needed_row(static_cast<std::size_t>(source_h), 0);
    for (const auto& ty : y_taps)
        for (int k = 0; k < 4; ++k)
            needed_row[static_cast<std::size_t>(ty.idx[k])] = 1;
    std::vector<float> horizontal(static_cast<std::size_t>(source_h) * width);
    for (std::int32_t sy = 0; sy < source_h; ++sy) {
        if (!needed_row[static_cast<std::size_t>(sy)])
            continue;
        const float* src_row = input + static_cast<std::size_t>(sy) * source_w;
        float* dst_row = horizontal.data() + static_cast<std::size_t>(sy) * width;
        for (std::int32_t x = 0; x < width; ++x) {
            const auto& tx = x_taps[static_cast<std::size_t>(x)];
            dst_row[x] = src_row[tx.idx[0]] * tx.w[0] + src_row[tx.idx[1]] * tx.w[1] +
                         src_row[tx.idx[2]] * tx.w[2] + src_row[tx.idx[3]] * tx.w[3];
        }
    }
    std::vector<float> output(out_size);
    for (std::int32_t y = 0; y < height; ++y) {
        const auto& ty = y_taps[static_cast<std::size_t>(y)];
        const float* r0 = horizontal.data() + static_cast<std::size_t>(ty.idx[0]) * width;
        const float* r1 = horizontal.data() + static_cast<std::size_t>(ty.idx[1]) * width;
        const float* r2 = horizontal.data() + static_cast<std::size_t>(ty.idx[2]) * width;
        const float* r3 = horizontal.data() + static_cast<std::size_t>(ty.idx[3]) * width;
        float* out_row = output.data() + static_cast<std::size_t>(y) * width;
        for (std::int32_t x = 0; x < width; ++x) {
            out_row[x] = r0[x] * ty.w[0] + r1[x] * ty.w[1] + r2[x] * ty.w[2] + r3[x] * ty.w[3];
        }
    }
    return output;
}

} // namespace trtmc::prompt_depth_anything
