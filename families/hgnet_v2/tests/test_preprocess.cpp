/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/hgnet_v2/runtime/preprocess.h"

#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

int main() {
    using trtmc::hgnet_v2::kImageSize;
    using trtmc::hgnet_v2::preprocess;
    using trtmc::internal::ImageFormat;
    using trtmc::internal::ImageView;
    constexpr std::uint32_t height = 743;
    constexpr std::uint32_t width = 517;
    std::vector<std::uint8_t> rgb(height * width * 3);
    for (std::uint32_t y = 0; y < height; ++y) {
        for (std::uint32_t x = 0; x < width; ++x) {
            const auto offset = (y * width + x) * 3;
            rgb[offset] = static_cast<std::uint8_t>(13 * x + 19 * y);
            rgb[offset + 1] = static_cast<std::uint8_t>(7 * x + 11 * y);
            rgb[offset + 2] = static_cast<std::uint8_t>(31 * x + 3 * y);
        }
    }
    const auto result = preprocess({rgb.data(), rgb.size(), height, width, 3, ImageFormat::UInt8});
    const auto matches = [&](std::uint32_t y, std::uint32_t x, std::array<int, 3> reference) {
        for (std::uint32_t c = 0; c < 3; ++c) {
            if (std::abs(result.at((c * kImageSize + y) * kImageSize + x) - reference[c] / 255.0F) >
                1e-7F)
                return false;
        }
        return true;
    };
    if (result.size() != 3 * kImageSize * kImageSize || !matches(0, 0, {3, 2, 1}) ||
        !matches(12, 23, {123, 27, 103}) || !matches(300, 401, {78, 211, 76}) ||
        !matches(639, 639, {67, 252, 45})) {
        std::cerr << "HGNetV2 resize differs from the Pillow reference\n";
        return 1;
    }

    std::vector<float> normalized;
    normalized.reserve(rgb.size());
    for (const auto value : rgb)
        normalized.push_back(value / 255.0F);
    const ImageView input{normalized.data(),   normalized.size() * sizeof(float), height, width, 3,
                          ImageFormat::Float32};
    if (preprocess(input) != result) {
        std::cerr << "Equivalent float and RGB8 images produced different resized pixels\n";
        return 1;
    }
    const std::vector<float> aligned(3 * kImageSize * kImageSize, 0.5F);
    const ImageView aligned_image{
        aligned.data(),      aligned.size() * sizeof(float), kImageSize, kImageSize, 3,
        ImageFormat::Float32};
    const std::array<float, 3> pixel{0.5F, 0.5F, 0.5F};
    const ImageView one_pixel{pixel.data(), sizeof(pixel), 1, 1, 3, ImageFormat::Float32};
    const auto resized_pixel = preprocess(one_pixel);
    if (preprocess(aligned_image) != resized_pixel || resized_pixel.front() != 128.0F / 255.0F) {
        std::cerr << "Float RGB8 conversion depends on input dimensions\n";
        return 1;
    }
    normalized.back() = std::numeric_limits<float>::quiet_NaN();
    try {
        (void)preprocess(input);
    } catch (const std::invalid_argument&) {
        return 0;
    }
    std::cerr << "HGNetV2 accepted a nonfinite input pixel\n";
    return 1;
}
