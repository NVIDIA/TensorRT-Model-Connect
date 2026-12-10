/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/pp_ocrv6_small_det/runtime/detector.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {

using trtmc::pp_ocrv6_small_det::decode_map;
using trtmc::pp_ocrv6_small_det::prepare_image;

void check(bool passed, const char* message) {
    if (!passed)
        throw std::runtime_error(message);
}

void test_preprocessing() {
    constexpr std::array<float, 3> red{1.0F, 0.0F, 0.0F};
    const auto prepared = prepare_image(red.data(), 1, 1);
    check(prepared.height == 736 && prepared.width == 736, "incorrect minimum image size");
    const auto plane = prepared.pixels.size() / 3;
    check(std::abs(prepared.pixels[0] - (-0.485F / 0.229F)) < 1e-6F, "incorrect blue plane");
    check(std::abs(prepared.pixels[plane] - (-0.456F / 0.224F)) < 1e-6F, "incorrect green plane");
    check(std::abs(prepared.pixels[2 * plane] - ((1.0F - 0.406F) / 0.225F)) < 1e-6F,
          "incorrect red plane");

    try {
        (void)prepare_image(red.data(), std::numeric_limits<int>::max(),
                            std::numeric_limits<int>::max());
        throw std::runtime_error("accepted an unaddressable RGB image");
    } catch (const std::invalid_argument& error) {
        check(std::string_view(error.what()).find("addressable size") != std::string_view::npos,
              "unexpected oversized image diagnostic");
    }

    for (float invalid : {-0.01F, 1.01F, std::numeric_limits<float>::quiet_NaN()}) {
        const std::array<float, 3> malformed{0.0F, invalid, 0.0F};
        try {
            (void)prepare_image(malformed.data(), 1, 1);
        } catch (const std::invalid_argument& error) {
            check(std::string_view(error.what()).find("finite RGB pixels") !=
                      std::string_view::npos,
                  "unexpected malformed pixel diagnostic");
            continue;
        }
        throw std::runtime_error("accepted a malformed pixel");
    }
}

void test_float_resize_coordinates() {
    constexpr int width = 896;
    constexpr int height = 416;
    std::vector<float> pixels(width * height * 3, 0.0F);
    for (int y = 0; y < height; ++y)
        pixels[(y * width + 340) * 3 + 2] = 1.0F;
    const auto resized = prepare_image(pixels.data(), height, width);
    check(resized.width == 1600 && resized.height == 736, "incorrect landscape resize");
    // A blue stripe at x=340 contributes 0.14001465 under FP32 center arithmetic.
    // Computing the center in double instead contributes 0.14.
    const float expected = (0.14001465F - 0.485F) / 0.229F;
    check(std::abs(resized.pixels[120 * resized.width + 606] - expected) < 2e-6F,
          "resize must preserve reference FP32 center rounding");
}

void test_downsampling() {
    constexpr int width = 6000;
    constexpr int height = 16;
    std::vector<float> pixels(width * height * 3, 0.0F);
    for (int y = 0; y < height; ++y)
        pixels[y * width * 3 + 5] = 1.0F;
    const auto resized = prepare_image(pixels.data(), height, width);
    check(resized.width == 4000 && resized.height == 32, "incorrect maximum image size");
    check(std::abs(resized.pixels[0] - ((0.375F - 0.485F) / 0.229F)) < 1e-6F,
          "downsampling must use the normalized triangle filter");
}

void test_decode() {
    constexpr int height = 40;
    constexpr int width = 64;
    std::vector<float> probability(height * width, 0.0F);
    for (int y = 12; y <= 20; ++y) {
        for (int x = 4; x <= 24; ++x)
            probability[y * width + x] = 0.9F;
        for (int x = 40; x <= 60; ++x)
            probability[y * width + x] = 0.425F;
    }
    const auto result = decode_map(probability.data(), height, width, 80, 128);
    check(result.image_height == 80 && result.image_width == 128, "wrong source image dimensions");
    check(result.boxes.size() == 2, "wrong count after region score filtering");
    check(result.boxes[0].class_id == 0 && std::abs(result.boxes[0].score - 0.9F) < 1e-6F,
          "wrong class or score");
    check(std::abs(result.boxes[1].score - 0.425F) < 1e-6F,
          "Tiny Det must keep text regions between the Tiny and Medium thresholds");
    const auto& box = result.boxes[0];
    check(box.x_min == 0 && box.y_min == 16 && box.x_max == 56 && box.y_max == 48,
          "wrong box after expansion, rescaling and clipping");

    std::fill(probability.begin(), probability.end(), 0.0F);
    for (int y = 12; y <= 20; ++y)
        for (int x = 45; x < width; ++x)
            probability[y * width + x] = 0.9F;
    constexpr int huge_width = std::numeric_limits<int>::max() - 1;
    const auto clipped = decode_map(probability.data(), height, width, 80, huge_width);
    check(clipped.boxes.size() == 1 && clipped.boxes[0].x_max == static_cast<float>(huge_width),
          "expanded coordinates must be clipped before integer conversion");

    probability.front() = std::numeric_limits<float>::infinity();
    try {
        (void)decode_map(probability.data(), height, width, 80, 128);
    } catch (const std::runtime_error& error) {
        check(std::string_view(error.what()).find("probability map contains invalid values") !=
                  std::string_view::npos,
              "unexpected malformed probability diagnostic");
        return;
    }
    throw std::runtime_error("accepted nonfinite probability map");
}

} // namespace

int main() {
    test_preprocessing();
    test_float_resize_coordinates();
    test_downsampling();
    test_decode();
}
