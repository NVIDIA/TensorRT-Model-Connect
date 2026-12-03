/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/zoedepth/runtime/preprocess.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace trtmc::zoedepth {
namespace {
struct Geometry {
    int height, width, pad_h, pad_w;
};
Geometry geometry(int height, int width) {
    if (height < 2 || width < 2 || height > 8192 || width > 8192 ||
        static_cast<std::int64_t>(height) * width > 16777216)
        throw std::invalid_argument("zoedepth requires a nonempty RGB image within its size limit");
    return {height, width, static_cast<int>(std::sqrt(height / 2.0) * 3),
            static_cast<int>(std::sqrt(width / 2.0) * 3)};
}
int reflect(int index, int length) {
    const int period = 2 * (length - 1);
    index %= period;
    if (index < 0)
        index += period;
    return index < length ? index : period - index;
}
float cubic1(float x) {
    return ((-0.75F + 2) * x - (-0.75F + 3)) * x * x + 1;
}
float cubic2(float x) {
    return ((-0.75F * x - 5 * -0.75F) * x + 8 * -0.75F) * x - 4 * -0.75F;
}
std::array<float, 4> coefficients(float t) {
    return {cubic2(t + 1), cubic1(t), cubic1(1 - t), cubic2(2 - t)};
}
} // namespace

std::vector<float> preprocess(const float* pixels, int height, int width) {
    if (!pixels)
        throw std::invalid_argument("zoedepth requires image pixels");
    const auto shape = geometry(height, width);
    const auto count = static_cast<std::size_t>(height) * width * 3;
    for (std::size_t i = 0; i < count; ++i)
        if (!std::isfinite(pixels[i]) || pixels[i] < 0 || pixels[i] > 1)
            throw std::invalid_argument("zoedepth expects finite RGB pixels in [0,1]");
    const int padded_h = height + 2 * shape.pad_h, padded_w = width + 2 * shape.pad_w;
    double scale_h = 384.0 / padded_h, scale_w = 512.0 / padded_w;
    if (std::abs(1 - scale_w) < std::abs(1 - scale_h))
        scale_h = scale_w;
    else
        scale_w = scale_h;
    const int output_h = static_cast<int>(std::nearbyint(scale_h * padded_h / 32)) * 32;
    const int output_w = static_cast<int>(std::nearbyint(scale_w * padded_w / 32)) * 32;
    if (output_h != 384 || output_w != 512)
        throw std::invalid_argument(
            "zoedepth image maps outside the 384x512 processed-image profile");
    std::vector<float> result(3 * 384 * 512);
    const auto sample = [&](int y, int x, int channel) {
        const auto yy = reflect(y - shape.pad_h, height), xx = reflect(x - shape.pad_w, width);
        return pixels[(static_cast<std::size_t>(yy) * width + xx) * 3 + channel];
    };
    for (int c = 0; c < 3; ++c)
        for (int y = 0; y < 384; ++y) {
            const float sy = (static_cast<float>(padded_h - 1) / 383) * y;
            const int y0 = static_cast<int>(sy), y1 = std::min(y0 + 1, padded_h - 1);
            const float fy = sy - y0;
            for (int x = 0; x < 512; ++x) {
                const float sx = (static_cast<float>(padded_w - 1) / 511) * x;
                const int x0 = static_cast<int>(sx), x1 = std::min(x0 + 1, padded_w - 1);
                const float fx = sx - x0;
                const float a = (1 - fx) * sample(y0, x0, c) + fx * sample(y0, x1, c);
                const float b = (1 - fx) * sample(y1, x0, c) + fx * sample(y1, x1, c);
                const float value = (1 - fy) * a + fy * b;
                result[(static_cast<std::size_t>(c) * 384 + y) * 512 + x] = (value - 0.5F) / 0.5F;
            }
        }
    return result;
}

std::vector<float> postprocess(const float* depth, int height, int width) {
    if (!depth)
        throw std::invalid_argument("zoedepth requires a predicted depth map");
    const auto shape = geometry(height, width);
    const int padded_h = height + 2 * shape.pad_h, padded_w = width + 2 * shape.pad_w;
    std::vector<float> result(static_cast<std::size_t>(height) * width);
    for (int y = 0; y < height; ++y) {
        const float sy = std::fma(384.0F / padded_h, y + shape.pad_h + 0.5F, -0.5F);
        const int y0 = static_cast<int>(std::floor(sy));
        const auto cy = coefficients(sy - y0);
        for (int x = 0; x < width; ++x) {
            const float sx = std::fma(512.0F / padded_w, x + shape.pad_w + 0.5F, -0.5F);
            const int x0 = static_cast<int>(std::floor(sx));
            const auto cx = coefficients(sx - x0);
            std::array<float, 4> rows{};
            for (int j = 0; j < 4; ++j) {
                const int yy = std::clamp(y0 + j - 1, 0, 383);
                for (int i = 0; i < 4; ++i) {
                    const int xx = std::clamp(x0 + i - 1, 0, 511);
                    rows[j] += depth[yy * 512 + xx] * cx[i];
                }
            }
            float value = 0;
            for (int j = 0; j < 4; ++j)
                value += rows[j] * cy[j];
            if (!std::isfinite(value))
                throw std::runtime_error("zoedepth nonfinite metric depth");
            result[static_cast<std::size_t>(y) * width + x] = value;
        }
    }
    return result;
}
} // namespace trtmc::zoedepth
