/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/colqwen2/runtime/preprocess.h"

#include <cmath>
#include <stdexcept>
namespace trtmc::colqwen2 {
std::vector<float> preprocess(Span<const float> pixels, int height, int width,
                              const std::vector<float>& mean, const std::vector<float>& deviation) {
    if (height != 224 || width != 224 || pixels.size() != 224 * 224 * 3 || !pixels.data() ||
        mean.size() != 3 || deviation.size() != 3)
        throw std::invalid_argument("colqwen2 requires 224x224 RGB values");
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
                                const float v = pixels[(row * 224 + col) * 3 + c];
                                if (!std::isfinite(v) || v < 0 || v > 1 ||
                                    !std::isfinite(deviation[c]) || deviation[c] <= 0)
                                    throw std::invalid_argument(
                                        "colqwen2 requires finite RGB in [0,1]");
                                const float normalized =
                                    (std::round(v * 255.F) / 255.F - mean[c]) / deviation[c];
                                for (int t = 0; t < 2; ++t)
                                    result[patch * 1176 + (c * 2 + t) * 196 + y * 14 + x] =
                                        normalized;
                            }
                }
    return result;
}
} // namespace trtmc::colqwen2
