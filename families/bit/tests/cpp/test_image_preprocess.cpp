/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/bit/runtime/image_preprocess.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <vector>

int main() {
    // Pillow BILINEAR: 4x2 -> 2x1. Downsampling uses a widened filter with
    // normalized edge weights. Each pass rounds back to uint8.
    const std::vector<std::uint8_t> rgb{
        0,  255, 0,  70,  185, 100, 140, 115, 200, 210, 45, 255,
        70, 185, 10, 140, 115, 110, 210, 45,  210, 255, 0,  255,
    };
    const auto values = trtmc::bit::preprocess({rgb.data(), rgb.size()}, 2, 4, 1);
    if (values.size() != 3 || std::abs(values[0] - (85.F / 255.F - 0.5F) * 2.F) > 1e-7F ||
        std::abs(values[1] - (170.F / 255.F - 0.5F) * 2.F) > 1e-7F) {
        return 1;
    }
    // Pillow 13.0.0 uses the vertical pass first for a 9x4 -> 4x2 resize.
    // These bytes are the center crop produced by its bilinear filter.
    std::vector<std::uint8_t> tall;
    for (int y = 0; y < 9; ++y) {
        for (int x = 0; x < 4; ++x) {
            tall.push_back((y * 97 + x * 47) % 256);
            tall.push_back((y * 13 + x * 51 + y * x * 21) % 256);
            tall.push_back((y * 51 + x * 72) % 256);
        }
    }
    const std::array<std::uint8_t, 12> expected{
        128, 126, 126, 117, 92, 114, 136, 126, 146, 119, 133, 134,
    };
    const auto portrait = trtmc::bit::preprocess({tall.data(), tall.size()}, 9, 4, 2);
    if (portrait.size() != expected.size())
        return 4;
    for (std::size_t i = 0; i < expected.size(); ++i) {
        if (std::abs(portrait[i] - (expected[i] / 255.F - 0.5F) * 2.F) > 1e-7F)
            return 5;
    }
    const auto cropped = trtmc::bit::preprocess({tall.data(), tall.size()}, 18, 2, 2);
    // Width equals the requested shortest edge, so resize is identity and
    // the output is the center two rows of the packed source.
    if (cropped.size() != 12 || std::abs(cropped[0] - (tall[48] / 255.F - 0.5F) * 2.F) > 1e-7F)
        return 6;

    // A packed single row whose aspect-ratio-preserving resize exceeds int32.
    constexpr auto width = std::numeric_limits<std::int32_t>::max() / trtmc::bit::kImageSide + 1;
    const std::vector<std::uint8_t> oversized(static_cast<std::size_t>(width) * 3);
    try {
        (void)trtmc::bit::preprocess({oversized.data(), oversized.size()}, 1, width);
        return 2;
    } catch (const std::invalid_argument& error) {
        return std::string_view(error.what()).find("dimensions exceed int32") ==
                       std::string_view::npos
                   ? 3
                   : 0;
    }
}
