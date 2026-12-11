/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/colqwen2/runtime/preprocess.h"

#include <cmath>
#include <stdexcept>
namespace trtmc::colqwen2 {
namespace {
float rescaled(float value) {
    if (!std::isfinite(value) || value < 0 || value > 1)
        throw std::invalid_argument("colqwen2 requires finite RGB in [0,1]");
    return std::round(value * 255.0F) / 255.0F;
}
float rescaled(std::uint8_t value) {
    return static_cast<float>(value) / 255.0F;
}
template <class Sample>
std::vector<float> patches(Span<const Sample> pixels, int height, int width,
                           const std::vector<float>& mean, const std::vector<float>& deviation) {
    if (height != 224 || width != 224 || pixels.size() != 224 * 224 * 3 || !pixels.data() ||
        mean.size() != 3 || deviation.size() != 3)
        throw std::invalid_argument("colqwen2 requires 224x224 RGB values");
    for (int c = 0; c < 3; ++c)
        if (!std::isfinite(mean[c]) || !std::isfinite(deviation[c]) || deviation[c] <= 0)
            throw std::invalid_argument("colqwen2 requires finite image normalization");
    std::vector<float> result(256 * 1176);
    for (int by = 0; by < 8; ++by)
        for (int bx = 0; bx < 8; ++bx)
            for (int iy = 0; iy < 2; ++iy)
                for (int ix = 0; ix < 2; ++ix) {
                    const int patch = ((by * 8 + bx) * 2 + iy) * 2 + ix;
                    for (int c = 0; c < 3; ++c)
                        for (int y = 0; y < 14; ++y)
                            for (int x = 0; x < 14; ++x) {
                                const int row = (by * 2 + iy) * 14 + y,
                                          col = (bx * 2 + ix) * 14 + x;
                                const float value = rescaled(pixels[(row * 224 + col) * 3 + c]);
                                const float normalized = (value - mean[c]) / deviation[c];
                                for (int t = 0; t < 2; ++t)
                                    result[patch * 1176 + (c * 2 + t) * 196 + y * 14 + x] =
                                        normalized;
                            }
                }
    return result;
}
} // namespace
std::vector<float> preprocess(Span<const float> pixels, int height, int width,
                              const std::vector<float>& mean, const std::vector<float>& deviation) {
    return patches(pixels, height, width, mean, deviation);
}
std::vector<float> preprocess(Span<const std::uint8_t> pixels, int height, int width,
                              const std::vector<float>& mean, const std::vector<float>& deviation) {
    return patches(pixels, height, width, mean, deviation);
}
} // namespace trtmc::colqwen2
