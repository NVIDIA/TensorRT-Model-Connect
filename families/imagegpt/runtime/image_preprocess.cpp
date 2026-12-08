/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/imagegpt/runtime/image_preprocess.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace trtmc {

namespace {

// Pillow's bilinear filter with uint8 rounding at each resize pass.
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

std::vector<PillowSpan> make_pillow_plan(std::int32_t input_size, std::int32_t output_size) {
    const double scale = static_cast<double>(input_size) / output_size;
    const double filter_scale = std::max(scale, 1.0);
    const double support = filter_scale;
    const double inverse_filter_scale = 1.0 / filter_scale;
    std::vector<PillowSpan> plan(static_cast<std::size_t>(output_size));
    for (std::int32_t output_index = 0; output_index < output_size; ++output_index) {
        const double center = (static_cast<double>(output_index) + 0.5) * scale;
        const auto first = static_cast<std::int32_t>(
            std::clamp(center - support + 0.5, 0.0, static_cast<double>(input_size)));
        const auto end = static_cast<std::int32_t>(
            std::clamp(center + support + 0.5, 0.0, static_cast<double>(input_size)));
        if (end <= first)
            throw std::runtime_error("imagegpt Pillow resize produced empty support");

        auto& span = plan[static_cast<std::size_t>(output_index)];
        span.first = first;
        std::vector<double> floating(static_cast<std::size_t>(end - first));
        double total = 0.0;
        for (std::int32_t index = first; index < end; ++index) {
            const double weight =
                pillow_bilinear((static_cast<double>(index) - center + 0.5) * inverse_filter_scale);
            floating[static_cast<std::size_t>(index - first)] = weight;
            total += weight;
        }
        if (!std::isfinite(total) || total == 0.0)
            throw std::runtime_error("imagegpt Pillow resize has invalid coefficients");
        span.weights.reserve(floating.size());
        for (double weight : floating) {
            const double scaled = weight / total * static_cast<double>(kPillowScale);
            if (!std::isfinite(scaled) ||
                scaled < static_cast<double>(std::numeric_limits<std::int32_t>::min()) ||
                scaled > static_cast<double>(std::numeric_limits<std::int32_t>::max())) {
                throw std::runtime_error("imagegpt Pillow resize coefficient overflowed");
            }
            span.weights.push_back(
                static_cast<std::int32_t>(scaled < 0.0 ? scaled - 0.5 : scaled + 0.5));
        }
    }
    return plan;
}

std::uint8_t apply_pillow_span(const std::uint8_t* source, std::size_t stride,
                               const PillowSpan& span) {
    std::int64_t sum = kPillowRounding;
    for (std::size_t index = 0; index < span.weights.size(); ++index) {
        sum += static_cast<std::int64_t>(
                   source[(static_cast<std::size_t>(span.first) + index) * stride]) *
               span.weights[index];
    }
    if (sum <= 0)
        return 0;
    return static_cast<std::uint8_t>(std::min<std::int64_t>(sum >> kPillowPrecisionBits, 255));
}

std::vector<float> resize_pillow_bilinear(const float* source, std::int32_t input_h,
                                          std::int32_t input_w, std::int32_t output_h,
                                          std::int32_t output_w) {
    std::vector<std::uint8_t> input(static_cast<std::size_t>(input_h) * input_w * 3U);
    std::transform(source, source + input.size(), input.begin(), [](float value) {
        return static_cast<std::uint8_t>(std::lround(std::clamp(value, 0.0F, 1.0F) * 255.0F));
    });

    const auto horizontal_plan = make_pillow_plan(input_w, output_w);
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

    const auto vertical_plan = make_pillow_plan(input_h, output_h);
    std::vector<float> output(static_cast<std::size_t>(output_h) * output_w * 3U);
    for (std::int32_t y = 0; y < output_h; ++y) {
        const auto& span = vertical_plan[static_cast<std::size_t>(y)];
        for (std::int32_t x = 0; x < output_w; ++x) {
            for (std::int32_t channel = 0; channel < 3; ++channel) {
                const auto source_offset = static_cast<std::size_t>(x) * 3U + channel;
                const auto target = (static_cast<std::size_t>(y) * output_w + x) * 3U + channel;
                output[target] = static_cast<float>(apply_pillow_span(
                                     horizontal.data() + source_offset,
                                     static_cast<std::size_t>(output_w) * 3U, span)) /
                                 255.0F;
            }
        }
    }
    return output;
}

} // namespace

std::vector<std::int32_t> preprocess_imagegpt_image(const float* pixels, std::int32_t height,
                                                    std::int32_t width,
                                                    const ImagegptPreprocessConfig& config) {
    if (!pixels || height <= 0 || width <= 0 || config.image_size <= 0 || config.clusters.empty())
        throw std::invalid_argument("imagegpt requires a nonempty image and color palette");
    for (const auto& cluster : config.clusters) {
        for (const auto value : cluster) {
            if (!std::isfinite(value))
                throw std::invalid_argument("imagegpt clusters must be finite");
        }
    }
    const auto resized =
        resize_pillow_bilinear(pixels, height, width, config.image_size, config.image_size);
    const auto count = static_cast<std::size_t>(config.image_size) * config.image_size;
    std::vector<std::int32_t> ids(count);
    for (std::size_t index = 0; index < count; ++index) {
        double normalized[3];
        double pixel_norm = 0;
        for (std::size_t channel = 0; channel < 3; ++channel) {
            const auto byte = std::lround(resized[3 * index + channel] * 255.0F);
            // Transformers casts the 1/127.5 rescale to float32, then subtracts 1.
            const float value = static_cast<float>(static_cast<double>(byte) / 127.5) - 1.0F;
            normalized[channel] = value;
            pixel_norm += static_cast<double>(value) * value;
        }
        double best = std::numeric_limits<double>::infinity();
        for (std::size_t cluster = 0; cluster < config.clusters.size(); ++cluster) {
            double dot = 0, cluster_norm = 0;
            for (std::size_t channel = 0; channel < 3; ++channel) {
                const auto value = config.clusters[cluster][channel];
                dot += normalized[channel] * value;
                cluster_norm += value * value;
            }
            const auto distance = pixel_norm - 2 * dot + cluster_norm;
            if (distance < best) {
                best = distance;
                ids[index] = static_cast<std::int32_t>(cluster);
            }
        }
    }
    return ids;
}

} // namespace trtmc
