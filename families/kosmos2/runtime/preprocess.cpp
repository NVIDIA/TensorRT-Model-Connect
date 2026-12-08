/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/kosmos2/runtime/preprocess.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
namespace trtmc::kosmos2 {
namespace {
struct Span {
    int first;
    std::vector<std::int32_t> weights;
};
double cubic(double x) {
    x = std::abs(x);
    if (x < 1)
        return ((1.5 * x - 2.5) * x * x + 1);
    if (x < 2)
        return ((-0.5 * x + 2.5) * x - 4) * x + 2;
    return 0;
}
std::vector<Span> plan(int input, int output, int first_output) {
    const double scale = static_cast<double>(input) / output;
    const double filter_scale = std::max(scale, 1.0), support = 2 * filter_scale;
    std::vector<Span> spans;
    for (int i = first_output; i < first_output + 224; ++i) {
        const double center = (i + 0.5) * scale;
        const int first = std::max(0, static_cast<int>(center - support + 0.5));
        const int last = std::min(input, static_cast<int>(center + support + 0.5));
        if (first >= last)
            throw std::runtime_error("kosmos2 empty bicubic resize support");
        std::vector<double> weights;
        double total = 0;
        for (int j = first; j < last; ++j) {
            const double weight = cubic((j - center + 0.5) * (1 / filter_scale));
            weights.push_back(weight);
            total += weight;
        }
        Span span{first, {}};
        for (double weight : weights) {
            const double value = weight / total * (1 << 22);
            span.weights.push_back(
                static_cast<std::int32_t>(value < 0 ? value - 0.5 : value + 0.5));
        }
        spans.push_back(std::move(span));
    }
    return spans;
}
std::uint8_t apply(const std::uint8_t* source, int stride, const Span& span) {
    std::int64_t sum = 1 << 21;
    for (std::size_t i = 0; i < span.weights.size(); ++i)
        sum += static_cast<std::int64_t>(source[(span.first + static_cast<int>(i)) * stride]) *
               span.weights[i];
    return static_cast<std::uint8_t>(std::clamp<std::int64_t>(sum >> 22, 0, 255));
}
} // namespace
std::vector<float> preprocess(const float* pixels, int height, int width) {
    if (!pixels || height < 1 || width < 1 || height > 8192 || width > 8192 ||
        static_cast<std::int64_t>(height) * width > 16777216)
        throw std::invalid_argument("kosmos2 requires a nonempty RGB image within its size limit");
    // The pinned CLIP processor carries KOSMOS-2's legacy use_square_size
    // flag: it resolves shortest_edge=224 to an explicit 224x224 resize.
    const int full_h = 224, full_w = 224;
    const auto xs = plan(width, full_w, (full_w - 224) / 2);
    const auto ys = plan(height, full_h, (full_h - 224) / 2);
    std::vector<std::uint8_t> bytes(static_cast<std::size_t>(height) * width * 3);
    for (std::size_t i = 0; i < bytes.size(); ++i) {
        if (!std::isfinite(pixels[i]) || pixels[i] < 0 || pixels[i] > 1)
            throw std::invalid_argument("kosmos2 expects finite RGB pixels in [0,1]");
        bytes[i] = static_cast<std::uint8_t>(std::lround(pixels[i] * 255));
    }
    std::vector<std::uint8_t> cropped(224 * 224 * 3);
    // Evaluate only the eventual crop, preserving Pillow's intermediate byte
    // rounding and its choice of first pass for the full resize geometry.
    if (height - full_h > 0 && height - full_h > 2 * (width - full_w)) {
        std::vector<std::uint8_t> intermediate(static_cast<std::size_t>(224) * width * 3);
        for (int y = 0; y < 224; ++y)
            for (int x = 0; x < width; ++x)
                for (int c = 0; c < 3; ++c)
                    intermediate[(static_cast<std::size_t>(y) * width + x) * 3 + c] =
                        apply(bytes.data() + x * 3 + c, width * 3, ys[y]);
        for (int y = 0; y < 224; ++y)
            for (int x = 0; x < 224; ++x)
                for (int c = 0; c < 3; ++c)
                    cropped[(y * 224 + x) * 3 + c] =
                        apply(intermediate.data() + static_cast<std::size_t>(y) * width * 3 + c, 3,
                              xs[x]);
    } else {
        std::vector<std::uint8_t> intermediate(static_cast<std::size_t>(height) * 224 * 3);
        for (int y = 0; y < height; ++y)
            for (int x = 0; x < 224; ++x)
                for (int c = 0; c < 3; ++c)
                    intermediate[(static_cast<std::size_t>(y) * 224 + x) * 3 + c] =
                        apply(bytes.data() + static_cast<std::size_t>(y) * width * 3 + c, 3, xs[x]);
        for (int y = 0; y < 224; ++y)
            for (int x = 0; x < 224; ++x)
                for (int c = 0; c < 3; ++c)
                    cropped[(y * 224 + x) * 3 + c] =
                        apply(intermediate.data() + x * 3 + c, 224 * 3, ys[y]);
    }
    constexpr std::array<float, 3> mean{0.48145466F, 0.4578275F, 0.40821073F};
    constexpr std::array<float, 3> deviation{0.26862954F, 0.26130258F, 0.27577711F};
    std::vector<float> output(3 * 224 * 224);
    for (int y = 0; y < 224; ++y)
        for (int x = 0; x < 224; ++x)
            for (int c = 0; c < 3; ++c)
                output[(c * 224 + y) * 224 + x] =
                    (static_cast<float>(cropped[(y * 224 + x) * 3 + c]) / 255.0F - mean[c]) /
                    deviation[c];
    return output;
}
} // namespace trtmc::kosmos2
