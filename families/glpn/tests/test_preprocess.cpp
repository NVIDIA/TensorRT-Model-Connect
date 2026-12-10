/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/glpn/runtime/preprocess.h"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

int main() {
    using trtmc::glpn::preprocess;
    using trtmc::internal::ImageFormat;
    using trtmc::internal::ImageView;
    constexpr std::uint32_t source_height = 35;
    constexpr std::uint32_t source_width = 39;
    constexpr std::uint32_t target = 32;
    std::vector<std::uint8_t> rgb(source_height * source_width * 3);
    for (std::uint32_t y = 0; y < source_height; ++y) {
        for (std::uint32_t x = 0; x < source_width; ++x) {
            const auto base = (y * source_width + x) * 3;
            rgb[base] = static_cast<std::uint8_t>(13 * x + 19 * y);
            rgb[base + 1] = static_cast<std::uint8_t>(7 * x + 11 * y);
            rgb[base + 2] = static_cast<std::uint8_t>(31 * x + 3 * y);
        }
    }
    const auto output =
        preprocess({rgb.data(), rgb.size(), source_height, source_width, 3, ImageFormat::UInt8},
                   target, target);
    // Rounded RGB pixels from Pillow BILINEAR, stored at the corresponding CHW addresses.
    const auto matches = [&](std::size_t y, std::size_t x, std::size_t channel, int value) {
        return std::abs(output.at((channel * target + y) * target + x) - value / 255.0F) < 1e-7F;
    };
    if (output.size() != 3 * target * target || !matches(0, 0, 0, 5) || !matches(12, 23, 1, 86) ||
        !matches(31, 31, 2, 74)) {
        std::cerr << "GLPN bilinear resize or CHW layout differs from Pillow\n";
        return 1;
    }

    std::vector<float> normalized;
    normalized.reserve(rgb.size());
    for (const auto value : rgb)
        normalized.push_back(value / 255.0F);
    const ImageView resized_float_input{
        normalized.data(),   normalized.size() * sizeof(float), source_height, source_width, 3,
        ImageFormat::Float32};
    if (preprocess(resized_float_input, target, target) != output) {
        std::cerr << "GLPN resizing differs for equivalent RGB8 and float inputs\n";
        return 1;
    }

    std::vector<float> pixels(3 * target * target, 0.25F);
    ImageView input{pixels.data(),       pixels.size() * sizeof(float), target, target, 3,
                    ImageFormat::Float32};
    if (preprocess(input, target, target).at(0) != 0.25F) {
        std::cerr << "GLPN modified aligned float RGB values\n";
        return 1;
    }
    for (const float invalid : {std::numeric_limits<float>::quiet_NaN(), 1.5F, -0.5F}) {
        pixels.back() = invalid;
        try {
            (void)preprocess(input, target, target);
        } catch (const std::invalid_argument&) {
            continue;
        }
        std::cerr << "GLPN accepted an invalid float image component\n";
        return 1;
    }
    return 0;
}
