/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/swiftformer/runtime/image_preprocess.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

using trtmc::swiftformer::preprocess_image;
using trtmc::swiftformer::PreprocessConfig;

void check_pixels(const std::vector<std::uint8_t>& rgb, int height, int width,
                  const PreprocessConfig& config, const std::vector<std::uint8_t>& expected) {
    std::vector<float> input;
    for (const auto pixel : rgb)
        input.push_back(pixel / 255.0F);
    const auto actual = preprocess_image(input.data(), height, width, config);
    if (actual.size() != expected.size())
        throw std::runtime_error("Incorrect RGB output size");
    const auto plane = expected.size() / 3;
    for (std::size_t i = 0; i < plane; ++i) {
        for (std::size_t c = 0; c < 3; ++c) {
            const auto normalized =
                (static_cast<float>(expected[3 * i + c] / 255.0) - config.image_mean[c]) /
                config.image_std[c];
            if (std::abs(actual[c * plane + i] - normalized) > 1e-6F)
                throw std::runtime_error("RGB resize or normalization differs from Pillow");
        }
    }
}

void check_rejected_pixel(float pixel) {
    try {
        const float rgb[]{pixel, 0.5F, 1.0F};
        (void)preprocess_image(rgb, 1, 1, PreprocessConfig{});
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("Invalid RGB pixel accepted");
}

void check_wide_index_math() {
    using namespace trtmc::swiftformer::detail;
    constexpr auto limit = std::numeric_limits<std::int32_t>::max();
    const auto range = pillow_tap_range(static_cast<double>(limit) - 0.25, 2.0, limit);
    if (range.first != limit - 2 || range.end != limit)
        throw std::runtime_error("Pillow tap bound must clamp before converting to int32");
    if (pillow_tap_byte_offset(1'000'000'000, 2) != 6'000'000'000ULL)
        throw std::runtime_error("Pillow RGB offset must preserve wide indexing");
    if (pillow_vertical_pass_first(limit, limit, 1, 2))
        throw std::runtime_error("Pillow pass order must preserve wide size differences");
}

} // namespace

int main() {
    // Pillow 13 Image.resize(..., BILINEAR) on non-square RGB inputs. The
    // first input takes the horizontal pass first and differs from bicubic.
    PreprocessConfig config;
    config.input_image_h = 3;
    config.input_image_w = 2;
    check_pixels({0, 255, 64, 96, 32, 0, 255, 1, 80, 255, 180, 52, 1, 150, 0, 0, 0, 255}, 2, 3,
                 config,
                 {36, 171, 40, 195, 13, 50, 98, 170, 37, 98, 35, 105, 160, 169, 33, 0, 56, 159});

    // Pillow 13 resizes vertically first when downsampling this tall input.
    config.input_image_h = 2;
    config.input_image_w = 3;
    std::vector<std::uint8_t> tall(54);
    for (std::size_t i = 0; i < tall.size(); ++i)
        tall[i] = static_cast<std::uint8_t>((i * 59 + 37) % 256);
    check_pixels(
        tall, 9, 2, config,
        {128, 126, 153, 141, 126, 130, 154, 126, 106, 113, 114, 141, 126, 127, 145, 139, 140, 148});
    check_rejected_pixel(std::numeric_limits<float>::quiet_NaN());
    check_rejected_pixel(1.1F);
    check_wide_index_math();
    config.image_std[0] = 0.0F;
    const float rgb[]{0.0F, 0.5F, 1.0F};
    try {
        (void)preprocess_image(rgb, 1, 1, config);
    } catch (const std::invalid_argument&) {
        return 0;
    }
    throw std::runtime_error("Invalid RGB std accepted");
}
