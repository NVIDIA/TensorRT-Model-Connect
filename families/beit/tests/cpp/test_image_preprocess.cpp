/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/beit/runtime/image_preprocess.h"

#include <array>
#include <cstddef>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

std::vector<float> formula_image(int height, int width) {
    std::vector<float> source;
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            for (int c = 0; c < 3; ++c) {
                source.push_back(static_cast<float>((x * 37 + y * 91 + c * 53 + x * y * 13) % 256) /
                                 255.0F);
            }
        }
    }
    return source;
}

template <std::size_t N>
bool check_resize(int height, int width, int output_height, int output_width,
                  const std::array<int, N>& expected) {
    const auto source = formula_image(height, width);
    const auto result =
        trtmc::beit::preprocess_image(source.data(), height, width, output_height, output_width);
    const auto plane = static_cast<std::size_t>(output_height) * output_width;
    if (result.size() != 3 * plane || N != 3 * plane)
        return false;
    for (std::size_t pixel = 0; pixel < plane; ++pixel) {
        for (std::size_t channel = 0; channel < 3; ++channel) {
            const auto value = static_cast<float>(expected[3 * pixel + channel] / 255.0);
            if (result[channel * plane + pixel] != (value - 0.5F) / 0.5F) {
                std::cerr << "Bilinear Pillow parity mismatch at pixel " << pixel << ", channel "
                          << channel << '\n';
                return false;
            }
        }
    }
    return true;
}

} // namespace

int main() {
    // Pillow 13 bilinear RGB bytes for vertical-first, horizontal-first,
    // one-axis and upscale requests, respectively.
    constexpr std::array<int, 36> vertical{
        104, 146, 130, 130, 143, 144, 136, 136, 140, 150, 120, 145, 143, 139, 137, 140, 105, 147,
        128, 123, 152, 143, 111, 150, 141, 112, 161, 128, 116, 146, 139, 122, 110, 132, 102, 140,
    };
    constexpr std::array<int, 18> horizontal{
        68, 118, 153, 126, 147, 183, 158, 153, 136, 144, 138, 122, 118, 131, 119, 153, 129, 117,
    };
    constexpr std::array<int, 18> one_axis{
        11, 64, 117, 56, 109, 162, 100, 153, 206, 106, 159, 212, 166, 219, 144, 226, 100, 76,
    };
    constexpr std::array<int, 36> upscale{
        0,  53,  106, 19, 72,  125, 37,  90,  143, 23, 76,  129, 43,  96,  149, 63,  116, 169,
        68, 121, 174, 92, 145, 198, 115, 168, 221, 91, 144, 197, 116, 169, 222, 141, 194, 247,
    };
    if (!check_resize(11, 7, 2, 6, vertical) || !check_resize(4, 5, 3, 2, horizontal) ||
        !check_resize(2, 4, 2, 3, one_axis) || !check_resize(2, 2, 4, 3, upscale))
        return 1;
    auto source = formula_image(2, 2);
    source.back() = std::numeric_limits<float>::quiet_NaN();
    try {
        trtmc::beit::preprocess_image(source.data(), 2, 2, 4, 3);
        std::cerr << "Preprocessing accepted a NaN pixel\n";
        return 1;
    } catch (const std::invalid_argument&) {
        return 0;
    }
}
