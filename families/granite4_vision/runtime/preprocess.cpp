/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/granite4_vision/runtime/preprocess.h"

#include <cmath>
#include <stdexcept>
namespace trtmc::granite4_vision {
std::vector<float> preprocess(const float* pixels, int height, int width,
                              const std::vector<float>& mean, const std::vector<float>& deviation) {
    if (!pixels || height != 384 || width != 384 || mean.size() != 3 || deviation.size() != 3)
        throw std::invalid_argument("granite4_vision requires one 384x384 RGB image");
    constexpr int plane = 384 * 384;
    std::vector<float> result(2 * 3 * plane);
    for (int i = 0; i < plane; ++i)
        for (int c = 0; c < 3; ++c) {
            const auto value = pixels[3 * i + c];
            if (!std::isfinite(value) || value < 0 || value > 1 || !std::isfinite(deviation[c]) ||
                deviation[c] <= 0)
                throw std::invalid_argument("granite4_vision requires finite RGB values in [0,1]");
            // At the native patch size the published global view and sole tile coincide.
            const float normalized = (std::round(value * 255.F) / 255.F - mean[c]) / deviation[c];
            result[c * plane + i] = result[(3 + c) * plane + i] = normalized;
        }
    return result;
}
} // namespace trtmc::granite4_vision
