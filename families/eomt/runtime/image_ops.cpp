/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// The antialiased tap/weight computation, int16 weight precision of the uint8 path, and separable
// interpolation loops are adapted from PyTorch v2.12.0, aten/src/ATen/native/cpu/UpSampleKernel.cpp
// (_compute_indices_min_size_weights_aa, _compute_index_ranges_int16_weights), BSD-3-Clause, which
// derives from Pillow's and Pillow-SIMD's Resample.c (MIT-CMU License). processed_size follows
// get_size_with_aspect_ratio in Hugging Face Transformers v5.2.0,
// src/transformers/image_transforms.py (Apache-2.0). The notices are reproduced in
// families/eomt/NOTICE.

#include "families/eomt/runtime/image_ops.h"

#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace trtmc::eomt {
namespace {

class ScopedNearestRounding {
  public:
    ScopedNearestRounding() : saved_(std::fegetround()) {
        if (saved_ != FE_TONEAREST)
            std::fesetround(FE_TONEAREST);
    }
    ~ScopedNearestRounding() {
        if (saved_ != FE_TONEAREST)
            std::fesetround(saved_);
    }
    ScopedNearestRounding(const ScopedNearestRounding&) = delete;
    ScopedNearestRounding& operator=(const ScopedNearestRounding&) = delete;

  private:
    int saved_;
};

// Volatile helpers prevent the optimizer from hoisting IEEE-754 ops out of ScopedNearestRounding.
double nearest_mul(double a, double b) {
    const volatile double va = a;
    const volatile double vb = b;
    const volatile double out = va * vb;
    return out;
}

double nearest_div(double a, double b) {
    const volatile double va = a;
    const volatile double vb = b;
    const volatile double out = va / vb;
    return out;
}

struct FixedSpan {
    std::int64_t first{0};
    std::vector<std::int32_t> weights;
};

struct FixedPlan {
    std::vector<FixedSpan> spans;
    unsigned precision{0};
};

// Deterministic round-half-to-even for non-negative finite doubles; independent of fesetround().
std::int64_t round_half_to_even_nonnegative(double value) {
    const double floored = std::floor(value);
    const double frac = value - floored;
    auto integer = static_cast<std::int64_t>(floored);
    if (frac > 0.5 || (frac == 0.5 && (integer & 1) != 0))
        ++integer;
    return integer;
}

void require_extent(ImageSize size, const char* what) {
    if (size.height <= 0 || size.width <= 0 ||
        static_cast<std::uint64_t>(size.height) > std::numeric_limits<std::size_t>::max() /
                                                      static_cast<std::uint64_t>(size.width) / 4 /
                                                      sizeof(float))
        throw std::invalid_argument(std::string("eomt ") + what + " must be a positive size");
}

FixedPlan fixed_plan(std::int64_t input, std::int64_t output) {
    const double scale = static_cast<double>(input) / static_cast<double>(output);
    const double support = scale >= 1.0 ? scale : 1.0;
    const double invscale = scale >= 1.0 ? 1.0 / scale : 1.0;
    const double max_size_d = std::ceil(support) * 2.0 + 1.0;
    if (!std::isfinite(max_size_d) || max_size_d <= 0.0 ||
        max_size_d > static_cast<double>(std::numeric_limits<std::int32_t>::max()))
        throw std::invalid_argument("eomt resize scale factor is out of range");
    const auto max_size = static_cast<std::int64_t>(max_size_d);

    struct DoubleSpan {
        std::int64_t first{0};
        std::vector<double> weights;
    };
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
            throw std::runtime_error("eomt resize produced an empty interpolation span");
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

    FixedPlan fixed;
    for (fixed.precision = 0; fixed.precision < 22; ++fixed.precision) {
        const auto next = static_cast<int>(0.5 + max_weight * (1 << (fixed.precision + 1)));
        if (next >= (1 << 15))
            break;
    }
    if (fixed.precision == 0)
        throw std::runtime_error("eomt resize has no usable weight precision");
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

} // namespace

ImageSize processed_size(ImageSize source, std::int32_t shortest_edge, std::int32_t longest_edge) {
    require_extent(source, "source image");
    if (shortest_edge <= 0 || longest_edge < shortest_edge)
        throw std::invalid_argument(
            "eomt resize edges must satisfy 0 < shortest_edge <= longest_edge");

    ScopedNearestRounding rounding_guard;
    const double height = static_cast<double>(source.height);
    const double width = static_cast<double>(source.width);
    const double small = std::min(height, width);
    const double large = std::max(height, width);

    std::int64_t size = shortest_edge;
    double raw_size = 0.0;
    bool capped = false;
    if (nearest_mul(nearest_div(large, small), static_cast<double>(shortest_edge)) >
        static_cast<double>(longest_edge)) {
        raw_size = nearest_div(nearest_mul(static_cast<double>(longest_edge), small), large);
        size = round_half_to_even_nonnegative(raw_size);
        capped = true;
    }

    ImageSize target{};
    if ((source.height <= source.width && source.height == size) ||
        (source.width <= source.height && source.width == size)) {
        target = source;
    } else if (source.width < source.height) {
        const double h_val =
            capped ? nearest_div(nearest_mul(raw_size, height), width)
                   : nearest_div(nearest_mul(static_cast<double>(size), height), width);
        if (!std::isfinite(h_val) || h_val < 1.0 ||
            h_val > static_cast<double>(std::numeric_limits<std::int32_t>::max()) || size < 1 ||
            size > std::numeric_limits<std::int32_t>::max())
            throw std::invalid_argument(
                "eomt resized image (extreme aspect ratio) is out of range");
        target.width = static_cast<std::int32_t>(size);
        target.height = static_cast<std::int32_t>(h_val);
    } else {
        const double w_val =
            capped ? nearest_div(nearest_mul(raw_size, width), height)
                   : nearest_div(nearest_mul(static_cast<double>(size), width), height);
        if (!std::isfinite(w_val) || w_val < 1.0 ||
            w_val > static_cast<double>(std::numeric_limits<std::int32_t>::max()) || size < 1 ||
            size > std::numeric_limits<std::int32_t>::max())
            throw std::invalid_argument(
                "eomt resized image (extreme aspect ratio) is out of range");
        target.height = static_cast<std::int32_t>(size);
        target.width = static_cast<std::int32_t>(w_val);
    }
    require_extent(target, "resized image (extreme aspect ratio)");
    return target;
}

std::vector<std::uint8_t> resize_uint8_antialias(const std::uint8_t* pixels, ImageSize source,
                                                 ImageSize target) {
    require_extent(source, "source image");
    require_extent(target, "target image");
    if (pixels == nullptr)
        throw std::invalid_argument("eomt source image is null");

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
        if (!std::isfinite(config.mean[channel]) || !std::isfinite(config.std[channel]))
            return false;
        const float fused_mean = config.mean[channel] * factor;
        const float fused_std = config.std[channel] * factor;
        if (!std::isfinite(fused_mean) || !std::isfinite(fused_std) || fused_std == 0.0F)
            return false;
        for (int value = 0; value <= 255; ++value) {
            const float normalized = (static_cast<float>(value) - fused_mean) / fused_std;
            if (!std::isfinite(normalized))
                return false;
        }
    }
    return true;
}

std::vector<float> preprocess(const std::uint8_t* pixels, std::int32_t height, std::int32_t width,
                              const PreprocessConfig& config, ImageSize* resized_out) {
    require_extent({config.height, config.width}, "model input");
    if (!normalization_is_finite(config))
        throw std::invalid_argument("eomt rescale_factor, image_mean and image_std must "
                                    "normalize 8-bit values to finite float32 values");
    const ImageSize resized =
        processed_size({height, width}, config.shortest_edge, config.longest_edge);
    if (resized.height > config.height || resized.width > config.width)
        throw std::invalid_argument("eomt resized image exceeds target canvas dimensions");
    if (resized_out != nullptr)
        *resized_out = resized;

    const auto resized_rgb = resize_uint8_antialias(pixels, {height, width}, resized);

    // Zero-pad bottom and right in uint8 before rescaling and normalization, matching
    // EomtImageProcessorFast._pad().
    const auto target_h = static_cast<std::size_t>(config.height);
    const auto target_w = static_cast<std::size_t>(config.width);
    const auto plane = target_h * target_w;
    const auto factor = static_cast<float>(1.0 / config.rescale_factor);

    std::vector<float> planar(plane * 3);
    for (std::size_t channel = 0; channel < 3; ++channel) {
        const float fused_mean = config.mean[channel] * factor;
        const float fused_std = config.std[channel] * factor;
        const float pad_value = (0.0F - fused_mean) / fused_std;
        float* out_plane = planar.data() + channel * plane;
        std::fill(out_plane, out_plane + plane, pad_value);
        for (std::int32_t y = 0; y < resized.height; ++y) {
            const std::uint8_t* src_row =
                resized_rgb.data() + static_cast<std::size_t>(y) * resized.width * 3;
            float* dst_row = out_plane + static_cast<std::size_t>(y) * target_w;
            for (std::int32_t x = 0; x < resized.width; ++x)
                dst_row[static_cast<std::size_t>(x)] =
                    (static_cast<float>(src_row[static_cast<std::size_t>(x) * 3 + channel]) -
                     fused_mean) /
                    fused_std;
        }
    }
    return planar;
}

std::vector<std::int32_t> unpad_resize_argmax(const float* scores, std::int32_t classes,
                                              ImageSize score_size, ImageSize valid_size,
                                              ImageSize out_size) {
    require_extent(score_size, "score map");
    require_extent(valid_size, "unpadded score map");
    require_extent(out_size, "segmentation size");
    if (valid_size.height > score_size.height || valid_size.width > score_size.width)
        throw std::invalid_argument("eomt unpadded size exceeds score map dimensions");
    if (scores == nullptr || classes <= 0)
        throw std::invalid_argument("eomt scores must be nonempty");

    const auto plane =
        static_cast<std::size_t>(score_size.height) * static_cast<std::size_t>(score_size.width);
    if (plane > std::numeric_limits<std::size_t>::max() / static_cast<std::size_t>(classes))
        throw std::invalid_argument("eomt score maps are too large");
    // Validate every score, including padded positions skipped by cropping.
    if (!std::all_of(scores, scores + plane * static_cast<std::size_t>(classes),
                     [](float value) { return std::isfinite(value); }))
        throw std::runtime_error("eomt semantic scores are not finite");

    // Matches torch.nn.functional.interpolate(mode="bilinear", align_corners=False) on the
    // cropped [classes, valid_size.height, valid_size.width] slice.
    struct Axis {
        std::vector<std::int32_t> low;
        std::vector<std::int32_t> high;
        std::vector<float> low_weight;
        std::vector<float> high_weight;
    };
    const auto axis = [](std::int32_t input, std::int32_t output) {
        Axis result;
        result.low.reserve(static_cast<std::size_t>(output));
        result.high.reserve(static_cast<std::size_t>(output));
        result.low_weight.reserve(static_cast<std::size_t>(output));
        result.high_weight.reserve(static_cast<std::size_t>(output));
        const float scale = static_cast<float>(input) / static_cast<float>(output);
        for (std::int32_t index = 0; index < output; ++index) {
            const float source = std::max(scale * (static_cast<float>(index) + 0.5F) - 0.5F, 0.0F);
            const auto low = std::min(static_cast<std::int32_t>(source), input - 1);
            const float lambda =
                low < input - 1 ? std::clamp(source - static_cast<float>(low), 0.0F, 1.0F) : 0.0F;
            result.low.push_back(low);
            result.high.push_back(low < input - 1 ? low + 1 : low);
            result.high_weight.push_back(lambda);
            result.low_weight.push_back(1.0F - lambda);
        }
        return result;
    };

    const auto rows = axis(valid_size.height, out_size.height);
    const auto columns = axis(valid_size.width, out_size.width);
    const auto score_stride = static_cast<std::size_t>(score_size.width);
    const auto out_w = static_cast<std::size_t>(out_size.width);

    std::vector<std::int32_t> labels(static_cast<std::size_t>(out_size.height) * out_w, 0);
    std::vector<float> best(out_w);
    for (std::int32_t y = 0; y < out_size.height; ++y) {
        const auto top =
            static_cast<std::size_t>(rows.low[static_cast<std::size_t>(y)]) * score_stride;
        const auto bottom =
            static_cast<std::size_t>(rows.high[static_cast<std::size_t>(y)]) * score_stride;
        const float top_weight = rows.low_weight[static_cast<std::size_t>(y)];
        const float bottom_weight = rows.high_weight[static_cast<std::size_t>(y)];
        auto* row_labels = labels.data() + static_cast<std::size_t>(y) * out_w;
        std::fill(best.begin(), best.end(), -std::numeric_limits<float>::infinity());
        for (std::int32_t label = 0; label < classes; ++label) {
            const float* source = scores + static_cast<std::size_t>(label) * plane;
            for (std::int32_t x = 0; x < out_size.width; ++x) {
                const auto left =
                    static_cast<std::size_t>(columns.low[static_cast<std::size_t>(x)]);
                const auto right =
                    static_cast<std::size_t>(columns.high[static_cast<std::size_t>(x)]);
                const float left_weight = columns.low_weight[static_cast<std::size_t>(x)];
                const float right_weight = columns.high_weight[static_cast<std::size_t>(x)];
                const float value = top_weight * (left_weight * source[top + left] +
                                                  right_weight * source[top + right]) +
                                    bottom_weight * (left_weight * source[bottom + left] +
                                                     right_weight * source[bottom + right]);
                if (!std::isfinite(value))
                    throw std::runtime_error("eomt semantic scores are not finite");
                // Strictly greater keeps the first maximum, matching torch.argmax.
                if (value > best[static_cast<std::size_t>(x)]) {
                    best[static_cast<std::size_t>(x)] = value;
                    row_labels[x] = label;
                }
            }
        }
    }
    return labels;
}

} // namespace trtmc::eomt
