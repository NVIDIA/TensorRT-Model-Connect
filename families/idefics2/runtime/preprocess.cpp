/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/idefics2/runtime/preprocess.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace trtmc::idefics2 {
namespace {
struct Span {
    int first;
    std::vector<std::int32_t> weights;
};
std::vector<Span> plan(int input, int output) {
    const double scale = static_cast<double>(input) / output, filter_scale = std::max(scale, 1.0);
    std::vector<Span> spans;
    for (int i = 0; i < output; ++i) {
        const double center = (i + 0.5) * scale;
        const int first = std::max(0, static_cast<int>(center - filter_scale + 0.5));
        const int last = std::min(input, static_cast<int>(center + filter_scale + 0.5));
        if (first >= last)
            throw std::runtime_error("idefics2 empty Pillow resize support");
        std::vector<double> weights;
        double total = 0;
        for (int j = first; j < last; ++j) {
            const double weight = std::max(0.0, 1 - std::abs((j - center + 0.5) / filter_scale));
            weights.push_back(weight);
            total += weight;
        }
        Span span{first, {}};
        for (double weight : weights)
            span.weights.push_back(static_cast<std::int32_t>(weight / total * (1 << 22) + 0.5));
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
std::vector<std::uint8_t> horizontal_first(const std::vector<std::uint8_t>& input, int h, int w) {
    const auto xs = plan(w, 378), ys = plan(h, 378);
    std::vector<std::uint8_t> intermediate(static_cast<std::size_t>(h) * 378 * 3),
        output(378 * 378 * 3);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < 378; ++x)
            for (int c = 0; c < 3; ++c)
                intermediate[(static_cast<std::size_t>(y) * 378 + x) * 3 + c] =
                    apply(input.data() + static_cast<std::size_t>(y) * w * 3 + c, 3, xs[x]);
    for (int y = 0; y < 378; ++y)
        for (int x = 0; x < 378; ++x)
            for (int c = 0; c < 3; ++c)
                output[(y * 378 + x) * 3 + c] =
                    apply(intermediate.data() + x * 3 + c, 378 * 3, ys[y]);
    return output;
}
} // namespace
std::vector<float> preprocess(const float* pixels, int height, int width) {
    if (!pixels || height < 2 || height != width || height > 378)
        throw std::invalid_argument(
            "idefics2 crop profile requires a square RGB image with side 2..378");
    std::vector<std::uint8_t> input(static_cast<std::size_t>(height) * width * 3);
    for (std::size_t i = 0; i < input.size(); ++i) {
        if (!std::isfinite(pixels[i]) || pixels[i] < 0 || pixels[i] > 1)
            throw std::invalid_argument("idefics2 expects finite RGB pixels in [0,1]");
        input[i] = static_cast<std::uint8_t>(std::lround(pixels[i] * 255));
    }
    std::vector<float> output;
    output.reserve(5 * 3 * 378 * 378);
    for (int crop = 0; crop < 5; ++crop) {
        const int x0 = crop == 4 ? 0 : (crop % 2) * (width / 2);
        const int y0 = crop == 4 ? 0 : (crop / 2) * (height / 2);
        const int w = crop == 4 ? width : ((crop % 2) ? width - x0 : width / 2);
        const int h = crop == 4 ? height : ((crop / 2) ? height - y0 : height / 2);
        std::vector<std::uint8_t> bytes(static_cast<std::size_t>(h) * w * 3);
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x)
                for (int c = 0; c < 3; ++c)
                    bytes[(y * w + x) * 3 + c] = input[((y + y0) * width + x + x0) * 3 + c];
        bytes = horizontal_first(bytes, h, w);
        for (int c = 0; c < 3; ++c)
            for (int y = 0; y < 378; ++y)
                for (int x = 0; x < 378; ++x)
                    output.push_back(
                        (static_cast<float>(bytes[(y * 378 + x) * 3 + c]) / 255.0F - 0.5F) / 0.5F);
    }
    return output;
}
} // namespace trtmc::idefics2
