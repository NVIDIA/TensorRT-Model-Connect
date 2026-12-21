/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// The antialiased tap/weight computation, int16 weight precision of the uint8 path, and separable
// interpolation loops are adapted from PyTorch v2.12.0, aten/src/ATen/native/cpu/UpSampleKernel.cpp
// (_compute_indices_min_size_weights_aa, _compute_index_ranges_int16_weights), BSD-3-Clause, which
// derives from Pillow's and Pillow-SIMD's Resample.c (MIT-CMU License). The notices are reproduced
// in families/edgetam/NOTICE.

#include "families/edgetam/runtime/image_ops.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace trtmc::edgetam {
namespace {

struct DoubleSpan {
    std::int64_t first{0};
    std::vector<double> weights;
};

struct FixedSpan {
    std::int64_t first{0};
    std::vector<std::int32_t> weights;
};

struct FixedPlan {
    std::vector<FixedSpan> spans;
    unsigned precision{0};
};

void require_extent(ImageSize size, const char* what) {
    if (size.height <= 0 || size.width <= 0 ||
        static_cast<std::uint64_t>(size.height) > std::numeric_limits<std::size_t>::max() /
                                                      static_cast<std::uint64_t>(size.width) / 4 /
                                                      sizeof(float))
        throw std::invalid_argument(std::string("edgetam ") + what + " must be a positive size");
}

std::vector<DoubleSpan> double_plan(std::int64_t input, std::int64_t output,
                                    double* max_weight_out) {
    const double scale = static_cast<double>(input) / static_cast<double>(output);
    const double support = scale >= 1.0 ? scale : 1.0;
    const double invscale = scale >= 1.0 ? 1.0 / scale : 1.0;
    const double max_size_d = std::ceil(support) * 2.0 + 1.0;
    if (!std::isfinite(max_size_d) || max_size_d <= 0.0 ||
        max_size_d > static_cast<double>(std::numeric_limits<std::int32_t>::max()))
        throw std::invalid_argument("edgetam resize scale factor is out of range");
    const auto max_size = static_cast<std::int64_t>(max_size_d);

    std::vector<DoubleSpan> plan(static_cast<std::size_t>(output));
    double max_weight = 0.0;
    for (std::int64_t index = 0; index < output; ++index) {
        const double center = scale * (static_cast<double>(index) + 0.5);
        const auto first =
            std::max<std::int64_t>(static_cast<std::int64_t>(center - support + 0.5), 0);
        auto size =
            std::min<std::int64_t>(static_cast<std::int64_t>(center + support + 0.5), input) -
            first;
        size = std::clamp<std::int64_t>(size, 0, max_size);
        if (size == 0)
            throw std::runtime_error("edgetam resize produced an empty interpolation span");
        auto& span = plan[static_cast<std::size_t>(index)];
        span.first = first;
        span.weights.resize(static_cast<std::size_t>(size));
        double total = 0.0;
        for (std::int64_t j = 0; j < size; ++j) {
            const double offset = (static_cast<double>(j + first) - center) + 0.5;
            const double x = std::abs(offset * invscale);
            const double weight = x < 1.0 ? 1.0 - x : 0.0;
            span.weights[static_cast<std::size_t>(j)] = weight;
            total += weight;
        }
        if (total != 0.0) {
            for (double& weight : span.weights) {
                weight /= total;
                max_weight = std::max(max_weight, weight);
            }
        }
    }
    if (max_weight_out != nullptr)
        *max_weight_out = max_weight;
    return plan;
}

FixedPlan fixed_plan(std::int64_t input, std::int64_t output) {
    double max_weight = 0.0;
    const auto plan = double_plan(input, output, &max_weight);
    FixedPlan fixed;
    for (fixed.precision = 0; fixed.precision < 22; ++fixed.precision) {
        const auto next = static_cast<int>(0.5 + max_weight * (1 << (fixed.precision + 1)));
        if (next >= (1 << 15))
            break;
    }
    if (fixed.precision == 0)
        throw std::runtime_error("edgetam resize has no usable weight precision");
    fixed.spans.resize(plan.size());
    for (std::size_t index = 0; index < plan.size(); ++index) {
        fixed.spans[index].first = plan[index].first;
        fixed.spans[index].weights.reserve(plan[index].weights.size());
        for (double weight : plan[index].weights) {
            const double scaled = weight * (1 << fixed.precision);
            fixed.spans[index].weights.push_back(static_cast<std::int16_t>(
                scaled < 0.0 ? static_cast<int>(-0.5 + scaled) : static_cast<int>(0.5 + scaled)));
        }
    }
    return fixed;
}

std::uint8_t apply_fixed(const std::uint8_t* source, std::ptrdiff_t stride, const FixedSpan& span,
                         unsigned precision) {
    std::int32_t sum = std::int32_t{1} << (precision - 1);
    for (std::size_t j = 0; j < span.weights.size(); ++j)
        sum += static_cast<std::int32_t>(source[static_cast<std::ptrdiff_t>(j) * stride]) *
               span.weights[j];
    return static_cast<std::uint8_t>(std::clamp(sum >> precision, 0, 255));
}

float apply_double(const float* source, std::ptrdiff_t stride, const DoubleSpan& span) {
    double sum = 0.0;
    for (std::size_t j = 0; j < span.weights.size(); ++j)
        sum +=
            static_cast<double>(source[static_cast<std::ptrdiff_t>(j) * stride]) * span.weights[j];
    return static_cast<float>(sum);
}

} // namespace

bool normalization_is_finite(const PreprocessConfig& config) {
    if (!(config.rescale_factor > 0.0) || !std::isfinite(config.rescale_factor))
        return false;
    const double inv_scale = 1.0 / config.rescale_factor;
    if (!std::isfinite(inv_scale) ||
        inv_scale > static_cast<double>(std::numeric_limits<float>::max()))
        return false;
    const auto factor = static_cast<float>(inv_scale);
    if (!std::isfinite(factor) || !(factor > 0.0F))
        return false;
    for (std::size_t channel = 0; channel < 3; ++channel) {
        if (!std::isfinite(config.mean[channel]) || !std::isfinite(config.std[channel]) ||
            !(config.std[channel] > 0.0F))
            return false;
        const float fused_mean = config.mean[channel] * factor;
        const float fused_std = config.std[channel] * factor;
        if (!std::isfinite(fused_mean) || !std::isfinite(fused_std) || !(fused_std > 0.0F))
            return false;
        for (int value = 0; value <= 255; ++value) {
            const float normalized = (static_cast<float>(value) - fused_mean) / fused_std;
            if (!std::isfinite(normalized))
                return false;
        }
        for (float value_f : {0.0F, 1.0F}) {
            const float normalized_f = (value_f - config.mean[channel]) / config.std[channel];
            if (!std::isfinite(normalized_f))
                return false;
        }
    }
    return true;
}

std::vector<std::uint8_t> resize_uint8_antialias(const std::uint8_t* pixels, ImageSize source,
                                                 ImageSize target) {
    require_extent(source, "source image");
    require_extent(target, "target image");
    if (pixels == nullptr)
        throw std::invalid_argument("edgetam source image is null");

    constexpr std::size_t kChannels = 3;
    std::vector<std::uint8_t> current(pixels, pixels + static_cast<std::size_t>(source.height) *
                                                           static_cast<std::size_t>(source.width) *
                                                           kChannels);
    ImageSize size = source;
    if (target.width != size.width) {
        const auto plan = fixed_plan(size.width, target.width);
        std::vector<std::uint8_t> next(static_cast<std::size_t>(size.height) *
                                       static_cast<std::size_t>(target.width) * kChannels);
        for (std::int32_t y = 0; y < size.height; ++y) {
            const auto* row = current.data() + static_cast<std::size_t>(y) * size.width * kChannels;
            auto* out = next.data() + static_cast<std::size_t>(y) * target.width * kChannels;
            for (std::int32_t x = 0; x < target.width; ++x) {
                const auto& span = plan.spans[static_cast<std::size_t>(x)];
                for (std::size_t c = 0; c < kChannels; ++c)
                    out[static_cast<std::size_t>(x) * kChannels + c] =
                        apply_fixed(row + static_cast<std::size_t>(span.first) * kChannels + c,
                                    static_cast<std::ptrdiff_t>(kChannels), span, plan.precision);
            }
        }
        current.swap(next);
        size.width = target.width;
    }
    if (target.height != size.height) {
        const auto plan = fixed_plan(size.height, target.height);
        const auto row_stride = static_cast<std::size_t>(size.width) * kChannels;
        const auto stride = static_cast<std::ptrdiff_t>(row_stride);
        std::vector<std::uint8_t> next(static_cast<std::size_t>(target.height) * row_stride);
        for (std::int32_t y = 0; y < target.height; ++y) {
            const auto& span = plan.spans[static_cast<std::size_t>(y)];
            const auto* column = current.data() + static_cast<std::size_t>(span.first) * row_stride;
            auto* out = next.data() + static_cast<std::size_t>(y) * row_stride;
            for (std::size_t offset = 0; offset < row_stride; ++offset)
                out[offset] = apply_fixed(column + offset, stride, span, plan.precision);
        }
        current.swap(next);
    }
    return current;
}

std::vector<float> resize_float32_antialias(const float* pixels, ImageSize source,
                                            ImageSize target) {
    require_extent(source, "source image");
    require_extent(target, "target image");
    if (pixels == nullptr)
        throw std::invalid_argument("edgetam source image is null");

    constexpr std::size_t kChannels = 3;
    const auto total = static_cast<std::size_t>(source.height) *
                       static_cast<std::size_t>(source.width) * kChannels;
    for (std::size_t i = 0; i < total; ++i) {
        if (!std::isfinite(pixels[i]))
            throw std::invalid_argument("edgetam float32 image contains non-finite values");
    }

    std::vector<float> current(pixels, pixels + total);
    ImageSize size = source;
    if (target.width != size.width) {
        const auto plan = double_plan(size.width, target.width, nullptr);
        std::vector<float> next(static_cast<std::size_t>(size.height) *
                                static_cast<std::size_t>(target.width) * kChannels);
        for (std::int32_t y = 0; y < size.height; ++y) {
            const auto* row = current.data() + static_cast<std::size_t>(y) * size.width * kChannels;
            auto* out = next.data() + static_cast<std::size_t>(y) * target.width * kChannels;
            for (std::int32_t x = 0; x < target.width; ++x) {
                const auto& span = plan[static_cast<std::size_t>(x)];
                for (std::size_t c = 0; c < kChannels; ++c)
                    out[static_cast<std::size_t>(x) * kChannels + c] =
                        apply_double(row + static_cast<std::size_t>(span.first) * kChannels + c,
                                     static_cast<std::ptrdiff_t>(kChannels), span);
            }
        }
        current.swap(next);
        size.width = target.width;
    }
    if (target.height != size.height) {
        const auto plan = double_plan(size.height, target.height, nullptr);
        const auto row_stride = static_cast<std::size_t>(size.width) * kChannels;
        const auto stride = static_cast<std::ptrdiff_t>(row_stride);
        std::vector<float> next(static_cast<std::size_t>(target.height) * row_stride);
        for (std::int32_t y = 0; y < target.height; ++y) {
            const auto& span = plan[static_cast<std::size_t>(y)];
            const auto* column = current.data() + static_cast<std::size_t>(span.first) * row_stride;
            auto* out = next.data() + static_cast<std::size_t>(y) * row_stride;
            for (std::size_t offset = 0; offset < row_stride; ++offset)
                out[offset] = apply_double(column + offset, stride, span);
        }
        current.swap(next);
    }
    return current;
}

std::vector<float> preprocess_uint8(const std::uint8_t* pixels, std::int32_t height,
                                    std::int32_t width, const PreprocessConfig& config) {
    require_extent({config.image_size, config.image_size}, "model input");
    if (!normalization_is_finite(config))
        throw std::invalid_argument("edgetam normalization parameters are not finite");
    const ImageSize target{config.image_size, config.image_size};
    const auto resized = resize_uint8_antialias(pixels, {height, width}, target);

    const auto plane =
        static_cast<std::size_t>(config.image_size) * static_cast<std::size_t>(config.image_size);
    const auto factor = static_cast<float>(1.0 / config.rescale_factor);
    std::vector<float> planar(plane * 3);
    for (std::size_t channel = 0; channel < 3; ++channel) {
        const float fused_mean = config.mean[channel] * factor;
        const float fused_std = config.std[channel] * factor;
        float* out_plane = planar.data() + channel * plane;
        for (std::size_t idx = 0; idx < plane; ++idx) {
            out_plane[idx] =
                (static_cast<float>(resized[idx * 3 + channel]) - fused_mean) / fused_std;
        }
    }
    return planar;
}

std::vector<float> preprocess_float32(const float* pixels, std::int32_t height, std::int32_t width,
                                      const PreprocessConfig& config) {
    require_extent({config.image_size, config.image_size}, "model input");
    if (!normalization_is_finite(config))
        throw std::invalid_argument("edgetam normalization parameters are not finite");
    const ImageSize target{config.image_size, config.image_size};
    const auto resized = resize_float32_antialias(pixels, {height, width}, target);

    const auto plane =
        static_cast<std::size_t>(config.image_size) * static_cast<std::size_t>(config.image_size);
    std::vector<float> planar(plane * 3);
    for (std::size_t channel = 0; channel < 3; ++channel) {
        const float mean_c = config.mean[channel];
        const float std_c = config.std[channel];
        float* out_plane = planar.data() + channel * plane;
        for (std::size_t idx = 0; idx < plane; ++idx) {
            const float value = (resized[idx * 3 + channel] - mean_c) / std_c;
            if (!std::isfinite(value))
                throw std::runtime_error("edgetam normalized float32 pixel is not finite");
            out_plane[idx] = value;
        }
    }
    return planar;
}

std::vector<float> upsample_masks_bilinear(const float* masks, std::int32_t num_masks,
                                           ImageSize source, ImageSize target) {
    require_extent(source, "low-resolution mask");
    require_extent(target, "output mask");
    if (masks == nullptr || num_masks <= 0)
        throw std::invalid_argument("edgetam masks must be nonempty");

    const auto src_plane =
        static_cast<std::size_t>(source.height) * static_cast<std::size_t>(source.width);
    const auto dst_plane =
        static_cast<std::size_t>(target.height) * static_cast<std::size_t>(target.width);
    if (src_plane > std::numeric_limits<std::size_t>::max() / static_cast<std::size_t>(num_masks) ||
        dst_plane > std::numeric_limits<std::size_t>::max() / static_cast<std::size_t>(num_masks))
        throw std::invalid_argument("edgetam mask buffer size overflows");

    const auto src_total = src_plane * static_cast<std::size_t>(num_masks);
    if (!std::all_of(masks, masks + src_total, [](float value) { return std::isfinite(value); }))
        throw std::runtime_error("edgetam low-resolution mask logits contain non-finite values");

    struct Axis {
        std::vector<std::int32_t> low;
        std::vector<std::int32_t> high;
        std::vector<float> low_weight;
        std::vector<float> high_weight;
    };
    const auto build_axis = [](std::int32_t input, std::int32_t output) {
        Axis result;
        result.low.reserve(static_cast<std::size_t>(output));
        result.high.reserve(static_cast<std::size_t>(output));
        result.low_weight.reserve(static_cast<std::size_t>(output));
        result.high_weight.reserve(static_cast<std::size_t>(output));
        const float scale = static_cast<float>(input) / static_cast<float>(output);
        for (std::int32_t index = 0; index < output; ++index) {
            const float coord = std::max(scale * (static_cast<float>(index) + 0.5F) - 0.5F, 0.0F);
            const auto low = std::min(static_cast<std::int32_t>(coord), input - 1);
            const float lambda =
                low < input - 1 ? std::clamp(coord - static_cast<float>(low), 0.0F, 1.0F) : 0.0F;
            result.low.push_back(low);
            result.high.push_back(low < input - 1 ? low + 1 : low);
            result.high_weight.push_back(lambda);
            result.low_weight.push_back(1.0F - lambda);
        }
        return result;
    };

    const auto rows = build_axis(source.height, target.height);
    const auto cols = build_axis(source.width, target.width);
    const auto src_w = static_cast<std::size_t>(source.width);
    const auto dst_w = static_cast<std::size_t>(target.width);

    std::vector<float> output(dst_plane * static_cast<std::size_t>(num_masks));
    for (std::int32_t m = 0; m < num_masks; ++m) {
        const float* src_plane_ptr = masks + static_cast<std::size_t>(m) * src_plane;
        float* dst_plane_ptr = output.data() + static_cast<std::size_t>(m) * dst_plane;
        for (std::int32_t y = 0; y < target.height; ++y) {
            const auto top =
                static_cast<std::size_t>(rows.low[static_cast<std::size_t>(y)]) * src_w;
            const auto bot =
                static_cast<std::size_t>(rows.high[static_cast<std::size_t>(y)]) * src_w;
            const float w_top = rows.low_weight[static_cast<std::size_t>(y)];
            const float w_bot = rows.high_weight[static_cast<std::size_t>(y)];
            float* dst_row = dst_plane_ptr + static_cast<std::size_t>(y) * dst_w;
            for (std::int32_t x = 0; x < target.width; ++x) {
                const auto left = static_cast<std::size_t>(cols.low[static_cast<std::size_t>(x)]);
                const auto right = static_cast<std::size_t>(cols.high[static_cast<std::size_t>(x)]);
                const float w_left = cols.low_weight[static_cast<std::size_t>(x)];
                const float w_right = cols.high_weight[static_cast<std::size_t>(x)];
                const float value = w_top * (w_left * src_plane_ptr[top + left] +
                                             w_right * src_plane_ptr[top + right]) +
                                    w_bot * (w_left * src_plane_ptr[bot + left] +
                                             w_right * src_plane_ptr[bot + right]);
                if (!std::isfinite(value))
                    throw std::runtime_error("edgetam upsampled mask logit is not finite");
                dst_row[static_cast<std::size_t>(x)] = value;
            }
        }
    }
    return output;
}

} // namespace trtmc::edgetam
