/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/colultravbert/runtime/image_preprocess.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
namespace trtmc::colultravbert {
namespace {
struct LanczosSpan {
    std::int32_t first{0};
    std::vector<std::int32_t> weights;
};
struct LanczosPlan {
    std::vector<LanczosSpan> spans;
    unsigned precision{0};
};

double apply_filter(double value) {
    value = std::abs(value);
    if (value == 0)
        return 1;
    if (value >= 3)
        return 0;
    constexpr double pi = 3.1415926535897932384626433832795;
    return (std::sin(pi * value) / (pi * value)) * (std::sin(pi * value / 3) / (pi * value / 3));
}

LanczosPlan make_lanczos_plan(std::int32_t input_size, std::int32_t output_size) {
    const double scale = static_cast<double>(input_size) / output_size;
    const double filter_scale = std::max(scale, 1.0);
    const double support = 3.0 * filter_scale;
    const double inverse_filter_scale = 1.0 / filter_scale;
    LanczosPlan plan;
    plan.spans.resize(static_cast<std::size_t>(output_size));
    std::vector<std::vector<double>> coefficients(static_cast<std::size_t>(output_size));
    double maximum = 0;
    for (std::int32_t output_index = 0; output_index < output_size; ++output_index) {
        const double center = (static_cast<double>(output_index) + 0.5) * scale;
        const auto first =
            std::max<std::int32_t>(0, static_cast<std::int32_t>(center - support + 0.5));
        const auto end =
            std::min<std::int32_t>(input_size, static_cast<std::int32_t>(center + support + 0.5));
        if (end <= first)
            throw std::runtime_error("colultravbert Lanczos resize produced empty support");

        auto& span = plan.spans[static_cast<std::size_t>(output_index)];
        span.first = first;
        std::vector<double> floating(static_cast<std::size_t>(end - first));
        double total = 0.0;
        for (std::int32_t index = first; index < end; ++index) {
            const double weight =
                apply_filter((static_cast<double>(index) - center + 0.5) * inverse_filter_scale);
            floating[static_cast<std::size_t>(index - first)] = weight;
            total += weight;
        }
        if (!std::isfinite(total) || total == 0.0)
            throw std::runtime_error("colultravbert Lanczos resize has invalid coefficients");
        for (double& weight : floating) {
            weight /= total;
            maximum = std::max(maximum, weight);
        }
        coefficients[static_cast<std::size_t>(output_index)] = std::move(floating);
    }
    // Match the publisher's UInt8 Lanczos coefficient quantization: the
    // largest positive normalized coefficient must fit a signed 16-bit value.
    for (; plan.precision < 22; ++plan.precision) {
        const auto next =
            static_cast<int>(0.5 + maximum * (std::int64_t{1} << (plan.precision + 1)));
        if (next >= (1 << 15))
            break;
    }
    for (std::size_t i = 0; i < coefficients.size(); ++i) {
        for (double weight : coefficients[i]) {
            const double scaled = weight * static_cast<double>(std::int64_t{1} << plan.precision);
            plan.spans[i].weights.push_back(
                static_cast<std::int32_t>(scaled < 0 ? scaled - .5 : scaled + .5));
        }
    }
    return plan;
}

std::uint8_t apply_lanczos_span(const std::uint8_t* source, std::int32_t stride,
                                const LanczosSpan& span, unsigned precision) {
    std::int64_t sum = std::int64_t{1} << (precision - 1);
    for (std::size_t index = 0; index < span.weights.size(); ++index) {
        sum += static_cast<std::int64_t>(
                   source[(span.first + static_cast<std::int32_t>(index)) * stride]) *
               span.weights[index];
    }
    if (sum <= 0)
        return 0;
    return static_cast<std::uint8_t>(std::min<std::int64_t>(sum >> precision, 255));
}

std::vector<uint8_t> resize(const std::vector<uint8_t>& source, int input, int output) {
    if (input == output)
        return source;
    auto plan = make_lanczos_plan(input, output);
    std::vector<uint8_t> horizontal(static_cast<size_t>(input) * output * 3);
    for (int y = 0; y < input; ++y)
        for (int x = 0; x < output; ++x)
            for (int c = 0; c < 3; ++c)
                horizontal[(static_cast<size_t>(y) * output + x) * 3 + c] =
                    apply_lanczos_span(source.data() + (static_cast<size_t>(y) * input) * 3 + c, 3,
                                       plan.spans[x], plan.precision);
    std::vector<uint8_t> result(static_cast<size_t>(output) * output * 3);
    for (int y = 0; y < output; ++y)
        for (int x = 0; x < output; ++x)
            for (int c = 0; c < 3; ++c)
                result[(static_cast<size_t>(y) * output + x) * 3 + c] = apply_lanczos_span(
                    horizontal.data() + x * 3 + c, output * 3, plan.spans[y], plan.precision);
    return result;
}
} // namespace
std::vector<float> prepare_document(const internal::ImageView& image) {
    if (!image.data || image.format != internal::ImageFormat::UInt8 || image.channels != 3 ||
        image.height != image.width || image.height == 0 || image.height > 4096 ||
        image.byte_size != static_cast<size_t>(image.height) * image.width * 3)
        throw std::invalid_argument(
            "colultravbert requires a square UInt8 RGB image with side 1 through 4096");
    const auto* begin = static_cast<const uint8_t*>(image.data);
    std::vector<uint8_t> source(begin, begin + image.byte_size);
    auto full = resize(source, static_cast<int>(image.height), 2560);
    auto global = resize(full, 2560, 512);
    std::vector<float> output(26 * 3 * 512 * 512);
    auto normalize = [](uint8_t x) { return (x / 255.F - .5F) / .5F; };
    for (size_t row = 0; row < 5; ++row)
        for (size_t col = 0; col < 5; ++col) {
            size_t tile = row * 5 + col;
            for (size_t y = 0; y < 512; ++y)
                for (size_t x = 0; x < 512; ++x)
                    for (size_t c = 0; c < 3; ++c)
                        output[(tile * 3 + c) * 512 * 512 + y * 512 + x] =
                            normalize(full[((row * 512 + y) * 2560 + col * 512 + x) * 3 + c]);
        }
    for (size_t y = 0; y < 512; ++y)
        for (size_t x = 0; x < 512; ++x)
            for (size_t c = 0; c < 3; ++c)
                output[(25 * 3 + c) * 512 * 512 + y * 512 + x] =
                    normalize(global[(y * 512 + x) * 3 + c]);
    return output;
}
} // namespace trtmc::colultravbert
