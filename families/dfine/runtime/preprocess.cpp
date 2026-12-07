/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/dfine/runtime/preprocess.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace trtmc::dfine {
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
            throw std::runtime_error("dfine empty Pillow resize support");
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
    const auto xs = plan(w, 640), ys = plan(h, 640);
    std::vector<std::uint8_t> intermediate(static_cast<std::size_t>(h) * 640 * 3),
        output(640 * 640 * 3);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < 640; ++x)
            for (int c = 0; c < 3; ++c)
                intermediate[(static_cast<std::size_t>(y) * 640 + x) * 3 + c] =
                    apply(input.data() + static_cast<std::size_t>(y) * w * 3 + c, 3, xs[x]);
    for (int y = 0; y < 640; ++y)
        for (int x = 0; x < 640; ++x)
            for (int c = 0; c < 3; ++c)
                output[(y * 640 + x) * 3 + c] =
                    apply(intermediate.data() + x * 3 + c, 640 * 3, ys[y]);
    return output;
}
} // namespace
std::vector<float> preprocess(const float* pixels, int height, int width) {
    if (!pixels || height < 1 || width < 1 || height > 8192 || width > 8192 ||
        static_cast<std::int64_t>(height) * width > 16777216)
        throw std::invalid_argument("dfine requires a nonempty RGB image within its size limit");
    std::vector<std::uint8_t> bytes(static_cast<std::size_t>(height) * width * 3);
    for (std::size_t i = 0; i < bytes.size(); ++i) {
        if (!std::isfinite(pixels[i]) || pixels[i] < 0 || pixels[i] > 1)
            throw std::invalid_argument("dfine expects finite RGB pixels in [0,1]");
        bytes[i] = static_cast<std::uint8_t>(std::lround(pixels[i] * 255));
    }
    // Pillow 13 chooses the first axis according to the relative shrink.
    const bool vertical_first = height - 640 > 0 && height - 640 > 2 * (width - 640);
    if (vertical_first) {
        std::vector<std::uint8_t> transposed(bytes.size());
        for (int y = 0; y < height; ++y)
            for (int x = 0; x < width; ++x)
                for (int c = 0; c < 3; ++c)
                    transposed[(static_cast<std::size_t>(x) * height + y) * 3 + c] =
                        bytes[(static_cast<std::size_t>(y) * width + x) * 3 + c];
        bytes = horizontal_first(transposed, width, height);
    } else
        bytes = horizontal_first(bytes, height, width);
    std::vector<float> output(3 * 640 * 640);
    for (int y = 0; y < 640; ++y)
        for (int x = 0; x < 640; ++x)
            for (int c = 0; c < 3; ++c) {
                const int index = vertical_first ? (x * 640 + y) * 3 + c : (y * 640 + x) * 3 + c;
                output[(c * 640 + y) * 640 + x] = static_cast<float>(bytes[index]) / 255.0F;
            }
    return output;
}
} // namespace trtmc::dfine
