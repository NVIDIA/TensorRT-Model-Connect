/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/focalnet/runtime/image_preprocess.h"

#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {

constexpr int kSize = 224;
constexpr std::array<std::array<int, 3>, 6> kLocations{{
    {1, 0, 0},
    {1, 0, 223},
    {2, 223, 0},
    {1, 223, 223},
    {2, 111, 112},
    {0, 112, 111},
}};

void check_image(int height, int width, const std::array<float, 6>& expected) {
    std::vector<float> image(static_cast<std::size_t>(height) * width * 3);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            for (int c = 0; c < 3; ++c) {
                const auto pixel = (43 * y + 37 * x + 21 * c + 3 * x * y) % 256;
                image[(y * width + x) * 3 + c] = static_cast<float>(pixel) / 255.0F;
            }
        }
    }
    const auto values = trtmc::focalnet::preprocess_image(image.data(), height, width);
    if (values.size() != 3 * kSize * kSize)
        throw std::runtime_error("incorrect crop size");
    for (std::size_t index = 0; index < kLocations.size(); ++index) {
        const auto [channel, y, x] = kLocations[index];
        const auto value = values[(channel * kSize + y) * kSize + x];
        if (!std::isfinite(value) || std::abs(value - expected[index]) > 1e-6F)
            throw std::runtime_error("preprocessing differs from Pillow resize and center crop");
    }
}

void check_rejection(const float* pixel, int height, int width, std::string_view diagnostic) {
    try {
        (void)trtmc::focalnet::preprocess_image(pixel, height, width);
    } catch (const std::invalid_argument& error) {
        if (error.what() != diagnostic)
            throw;
        return;
    }
    throw std::runtime_error("preprocessing accepted an invalid input");
}

} // namespace

int main() {
    try {
        // Reference: Pillow 13 bilinear RGB resize, then the checkpoint's center crop and norm.
        check_image(317, 467,
                    {-0.740196F, -0.565126F, 0.2347713F, 0.3102242F, 1.9951199F, 0.3651854F});
        check_image(467, 317,
                    {0.48529422F, 0.6953782F, 0.9842268F, -0.179972F, 0.1824837F, -0.097183F});
        check_image(173, 215,
                    {0.29271722F, 1.0805323F, -0.0963834F, 0.5728292F, 0.8447932F, 0.0740646F});
        check_image(900, 300,
                    {-0.35504198F, 1.1330533F, 0.79250562F, -1.1428571F, 0.77507645F, 1.1357993F});
        using namespace trtmc::focalnet::detail;
        constexpr auto large = std::numeric_limits<std::int32_t>::max();
        const auto span = pillow_tap_range(static_cast<double>(large) - 0.25, 8.0, large);
        if (span.first != large - 8 || span.end != large ||
            pillow_tap_byte_offset(large - 1, 2) != 6ULL * (large - 1) ||
            pillow_vertical_pass_first(large, large, 1, 1) ||
            !pillow_vertical_pass_first(900, 300, 768, 256))
            throw std::runtime_error("incorrect Pillow resize bounds or pass order");
        const std::array<float, 3> invalid{0.0F, std::numeric_limits<float>::quiet_NaN(), 0.0F};
        check_rejection(invalid.data(), 1, 1, "focalnet expects finite RGB pixels in [0, 1]");
        check_rejection(invalid.data(), 1, large, "focalnet source or resized image is too large");
        check_rejection(nullptr, 1, 1, "focalnet source image must be non-empty");
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
