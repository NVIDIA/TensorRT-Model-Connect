/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/glm4v_moe/runtime/preprocess.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace trtmc::glm4v_moe {
std::vector<float> preprocess(const float* pixels, int height, int width) {
    if (!pixels || height != 224 || width != 224)
        throw std::invalid_argument("glm4v_moe requires a 224x224 RGB image");
    std::vector<std::uint8_t> bytes(224 * 224 * 3);
    for (std::size_t i = 0; i < bytes.size(); ++i) {
        if (!std::isfinite(pixels[i]) || pixels[i] < 0 || pixels[i] > 1)
            throw std::invalid_argument("glm4v_moe expects finite RGB pixels in [0,1]");
        bytes[i] = static_cast<std::uint8_t>(std::lround(pixels[i] * 255));
    }
    constexpr std::array<float, 3> mean{0.48145466F, 0.4578275F, 0.40821073F};
    constexpr std::array<float, 3> deviation{0.26862954F, 0.26130258F, 0.27577711F};
    std::vector<float> output;
    output.reserve(256 * 1176);
    // Group patches by their 2x2 spatial merger, then C,T,patch-Y,patch-X.
    // The processor duplicates a still image for its two temporal samples.
    for (int group_y = 0; group_y < 8; ++group_y)
        for (int group_x = 0; group_x < 8; ++group_x)
            for (int dy = 0; dy < 2; ++dy)
                for (int dx = 0; dx < 2; ++dx)
                    for (int c = 0; c < 3; ++c)
                        for (int t = 0; t < 2; ++t)
                            for (int y = 0; y < 14; ++y)
                                for (int x = 0; x < 14; ++x) {
                                    const int iy = (group_y * 2 + dy) * 14 + y;
                                    const int ix = (group_x * 2 + dx) * 14 + x;
                                    output.push_back(
                                        (static_cast<float>(bytes[(iy * 224 + ix) * 3 + c]) /
                                             255.0F -
                                         mean[c]) /
                                        deviation[c]);
                                }
    return output;
}
} // namespace trtmc::glm4v_moe
