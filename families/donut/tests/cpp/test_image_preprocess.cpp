/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/donut/runtime/image_preprocess.h"

#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

template <std::size_t Count>
void check_downsample(unsigned height, unsigned width, unsigned target_height,
                      unsigned target_width, const std::array<int, Count>& expected) {
    std::vector<float> rgb;
    for (unsigned y = 0; y < height; ++y) {
        for (unsigned x = 0; x < width; ++x) {
            const float value = (x * 3 + y * 2 + x * y) % 7 < 3 ? 1.0F : 0.0F;
            rgb.insert(rgb.end(), {value, value, value});
        }
    }
    const auto result =
        trtmc::donut::preprocess_image(rgb.data(), height, width, target_height, target_width);
    if (result.size() != 3 * expected.size())
        throw std::runtime_error("Unexpected downsampled image size");
    for (std::size_t index = 0; index < result.size(); ++index) {
        const float value = static_cast<float>(expected[index % Count] / 255.0) * 2.0F - 1.0F;
        if (std::abs(result[index] - value) > 1e-7F)
            throw std::runtime_error("Downsampling differs from the Pillow reference");
    }
}

} // namespace

int main() {
    using trtmc::donut::preprocess_image;

    // High-contrast edges exercise negative Lanczos taps and clipping.
    const std::array<float, 12> gray{1, 0, 0, 1, 0, 1, 1, 0, 1, 0, 0, 1};
    std::vector<float> rgb;
    for (float value : gray) {
        rgb.insert(rgb.end(), {value, 0.0F, 1.0F});
    }
    // Pillow Image.resize((7, 5), Image.Resampling.LANCZOS) on the red plane.
    const std::array<int, 35> expected{
        255, 199, 0, 0,   0,   199, 255, 145, 135, 113, 110, 113, 135, 145, 0, 72,  235, 255,
        235, 72,  0, 145, 135, 113, 110, 113, 135, 145, 255, 199, 0,   0,   0, 199, 255,
    };
    const auto output = preprocess_image(rgb.data(), 3, 4, 5, 7);
    if (output.size() != 3 * expected.size()) {
        throw std::runtime_error("Unexpected resized image size");
    }
    for (std::size_t i = 0; i < expected.size(); ++i) {
        const float red = static_cast<float>(expected[i] / 255.0) * 2.0F - 1.0F;
        if (std::abs(output[i] - red) > 1e-7F || output[expected.size() + i] != -1.0F ||
            output[2 * expected.size() + i] != 1.0F) {
            throw std::runtime_error("Lanczos resize or RGB planar packing differs from reference");
        }
    }

    // Pillow 13 reference values for vertical-first and horizontal-first downsampling.
    check_downsample(8, 5, 3, 4, std::array{159, 37, 144, 45, 78, 155, 85, 187, 107, 109, 109, 84});
    check_downsample(
        8, 8, 5, 3,
        std::array{103, 110, 149, 102, 98, 90, 123, 204, 233, 100, 155, 166, 117, 97, 100});

    rgb.front() = std::numeric_limits<float>::infinity();
    try {
        (void)preprocess_image(rgb.data(), 3, 4, 5, 7);
    } catch (const std::invalid_argument&) {
        return 0;
    }
    throw std::runtime_error("Preprocessing accepted a nonfinite pixel");
}
