/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/sapiens2/runtime/image_preprocess.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
namespace trtmc::sapiens2 {
Crop crop_geometry(const std::array<float, 4>& region) {
    Crop crop{region[0] + 0.5F * region[2], region[1] + 0.5F * region[3], region[2] * 1.25F,
              region[3] * 1.25F, false};
    if (crop.width > crop.height * 0.75F)
        crop.height = crop.width / 0.75F;
    else
        crop.width = crop.height * 0.75F;
    crop.bilinear = std::min(767.F / crop.width, 1023.F / crop.height) < 1.F;
    return crop;
}
namespace {
std::array<float, 4> cubic_weights(float t) {
    auto inner = [](float x) { return ((1.25F * x - 2.25F) * x) * x + 1.F; };
    auto outer = [](float x) { return ((-0.75F * x + 3.75F) * x - 6.F) * x + 3.F; };
    return {outer(t + 1.F), inner(t), inner(1.F - t), outer(2.F - t)};
}
float interpolate(const std::array<float, 4>& values, const std::array<float, 4>& weights) {
    return values[0] * weights[0] + values[1] * weights[1] + values[2] * weights[2] +
           values[3] * weights[3];
}
} // namespace
std::vector<float> preprocess_image(const float* pixels, int height, int width, const Crop& crop,
                                    const std::array<float, 3>& mean,
                                    const std::array<float, 3>& std) {
    constexpr std::size_t plane = 1024 * 768;
    std::vector<float> result(3 * plane);
    const float scale_x = (1.F / crop.width) * 767.F, scale_y = (1.F / crop.height) * 1023.F;
    auto sample = [&](int y, int x, int c) {
        return x < 0 || x >= width || y < 0 || y >= height
                   ? 0.F
                   : pixels[(static_cast<std::size_t>(y) * width + x) * 3 + c] * 255.F;
    };
    for (int y = 0; y < 1024; ++y)
        for (int x = 0; x < 768; ++x) {
            const float px = x / scale_x + crop.center_x - 0.5F * crop.width;
            const float py = y / scale_y + crop.center_y - 0.5F * crop.height;
            const float gx = (2.F * px) / (width - 1) - 1.F, gy = (2.F * py) / (height - 1) - 1.F;
            // Preserve the CPU reference's normalized-grid round trip.
            const float ix = (gx + 1.F) * ((width - 1) * 0.5F),
                        iy = (gy + 1.F) * ((height - 1) * 0.5F);
            const int left = static_cast<int>(std::floor(ix)),
                      top = static_cast<int>(std::floor(iy));
            const float tx = ix - left, ty = iy - top;
            for (int c = 0; c < 3; ++c) {
                float value;
                if (crop.bilinear) {
                    const float nw = (1.F - tx) * (1.F - ty), ne = tx * (1.F - ty),
                                sw = (1.F - tx) * ty, se = tx * ty;
                    value = sample(top, left, c) * nw + sample(top, left + 1, c) * ne +
                            sample(top + 1, left, c) * sw + sample(top + 1, left + 1, c) * se;
                } else {
                    const auto wx = cubic_weights(tx), wy = cubic_weights(ty);
                    std::array<float, 4> rows;
                    for (int j = 0; j < 4; ++j) {
                        const std::array<float, 4> values{
                            sample(top + j - 1, left - 1, c), sample(top + j - 1, left, c),
                            sample(top + j - 1, left + 1, c), sample(top + j - 1, left + 2, c)};
                        rows[j] = interpolate(values, wx);
                    }
                    value = interpolate(rows, wy);
                }
                result[static_cast<std::size_t>(c) * plane + y * 768 + x] =
                    (value - mean[c] * 255.F) / (std[c] * 255.F);
            }
        }
    return result;
}
} // namespace trtmc::sapiens2
