/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/deit/runtime/image_preprocess.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

constexpr trtmc::DeitPreprocessConfig kConfig{
    3, 6, {0.485F, 0.456F, 0.406F}, {0.229F, 0.224F, 0.225F}};

void check(std::int32_t width, std::int32_t height, const std::array<std::uint8_t, 27>& resized) {
    std::vector<float> source;
    for (std::int32_t y = 0; y < height; ++y) {
        for (std::int32_t x = 0; x < width; ++x) {
            for (std::int32_t c = 0; c < 3; ++c)
                source.push_back(static_cast<float>((x * 37 + y * 53 + c * 71) % 256) / 255.0F);
        }
    }
    const auto output = trtmc::preprocess_deit_image(source.data(), height, width, kConfig);
    if (output.size() != resized.size())
        throw std::runtime_error("DeiT crop has the wrong number of pixels");
    for (std::size_t pixel = 0; pixel < 9; ++pixel) {
        for (std::size_t c = 0; c < 3; ++c) {
            const auto expected =
                (static_cast<float>(resized[pixel * 3 + c]) / 255.0F - kConfig.image_mean[c]) /
                kConfig.image_std[c];
            if (!(std::abs(output[c * 9 + pixel] - expected) <= 1e-6F))
                throw std::runtime_error("DeiT crop differs from Pillow bicubic RGB");
        }
    }
}

void rejects_nonfinite_pixels() {
    const std::array<float, 3> pixel{0.0F, std::numeric_limits<float>::quiet_NaN(), 1.0F};
    try {
        trtmc::preprocess_deit_image(pixel.data(), 1, 1, kConfig);
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("DeiT accepted a nonfinite source pixel");
}

void rejects_normalization_overflow() {
    auto config = kConfig;
    config.image_std[0] = std::numeric_limits<float>::denorm_min();
    const std::array<float, 3> rgb{1.0F, 1.0F, 1.0F};
    try {
        trtmc::preprocess_deit_image(rgb.data(), 1, 1, config);
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("DeiT accepted a normalization that overflows float32");
}

} // namespace

int main() {
    // Pillow 12 RGB resize to 6x6 followed by crop((1, 1, 4, 4)).
    check(7, 5, {84, 154, 187, 127, 219, 61,  170, 137, 80,  129, 228, 83, 181, 197,
                 39, 246, 55,  97,  183, 149, 42,  183, 113, 104, 162, 58, 146});
    check(13, 3, {110, 182, 170, 187, 69,  76,  62, 79,  167, 144, 185, 80,  182, 52,
                  104, 52,  113, 194, 177, 167, 46, 160, 57,  138, 64,  149, 199});
    check(3, 13, {160, 156, 119, 183, 109, 87,  189, 98,  79,  91, 81,  152, 114, 101,
                  180, 114, 122, 186, 125, 185, 73,  139, 164, 96, 160, 129, 99});
    rejects_nonfinite_pixels();
    rejects_normalization_overflow();
}
