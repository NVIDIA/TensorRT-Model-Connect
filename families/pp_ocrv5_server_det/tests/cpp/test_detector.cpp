/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/pp_ocrv5_server_det/runtime/detector.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {

using trtmc::pp_ocrv5_server_det::decode_map;
using trtmc::pp_ocrv5_server_det::prepare_image;

void check(bool passed, const char* message) {
    if (!passed)
        throw std::runtime_error(message);
}

void test_preprocessing() {
    constexpr std::array<float, 3> red{1.0F, 0.0F, 0.0F};
    const auto prepared = prepare_image(red.data(), 1, 1);
    check(prepared.height == 32 && prepared.width == 32, "incorrect aligned minimum image size");
    const auto plane = prepared.pixels.size() / 3;
    check(std::abs(prepared.pixels[0] - (-0.485F / 0.229F)) < 1e-6F, "incorrect blue plane");
    check(std::abs(prepared.pixels[plane] - (-0.456F / 0.224F)) < 1e-6F, "incorrect green plane");
    check(std::abs(prepared.pixels[2 * plane] - ((1.0F - 0.406F) / 0.225F)) < 1e-6F,
          "incorrect red plane");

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

void test_resize_policy() {
    constexpr int width = 912;
    constexpr int height = 400;
    std::vector<float> pixels(width * height * 3, 0.25F);
    const auto resized = prepare_image(pixels.data(), height, width);
    // 912/32 = 28.5 and 400/32 = 12.5. Both ties round to the even multiple.
    check(resized.width == 896 && resized.height == 384, "incorrect round-to-even alignment");
    check(std::abs(resized.pixels.front() - ((0.25F - 0.485F) / 0.229F)) < 2e-6F,
          "antialiasing must preserve a constant field");
}

void test_downsampling() {
    constexpr int width = 1920;
    constexpr int height = 64;
    std::vector<float> pixels(width * height * 3, 0.0F);
    for (int y = 0; y < height; ++y)
        pixels[y * width * 3 + 5] = 1.0F;
    const auto resized = prepare_image(pixels.data(), height, width);
    check(resized.width == 960 && resized.height == 32, "incorrect maximum image size");
    check(std::abs(resized.pixels[0] - ((3.0F / 7.0F - 0.485F) / 0.229F)) < 1e-6F,
          "downsampling must use the normalized triangle filter");
}

void test_box_score_threshold_uses_full_precision() {
    constexpr int width = 16;
    std::vector<float> probability(width * width, 0.0F);
    const float above_threshold = 0.6F;
    const float below_threshold = std::nextafter(above_threshold, 0.0F);
    for (int index = 0; index < 25; ++index)
        probability[(index / 5 + 5) * width + index % 5 + 5] = above_threshold;
    const auto positive = decode_map(probability.data(), width, width, width, width);
    check(positive.boxes.size() == 1 && positive.boxes.front().score == above_threshold,
          "a mean above 0.6 must pass the confidence threshold");
    for (int index = 0; index < 25; ++index) {
        probability[(index / 5 + 5) * width + index % 5 + 5] =
            index < 11 ? below_threshold : above_threshold;
    }
    check(decode_map(probability.data(), width, width, width, width).boxes.empty(),
          "a mean below 0.6 must not round up to the confidence threshold");
}

void test_decode() {
    constexpr int height = 40;
    constexpr int width = 64;
    std::vector<float> probability(height * width, 0.0F);
    for (int y = 12; y <= 20; ++y) {
        for (int x = 4; x <= 24; ++x)
            probability[y * width + x] = 0.9F;
        for (int x = 40; x <= 60; ++x)
            probability[y * width + x] = 0.5F;
    }
    const auto result = decode_map(probability.data(), height, width, 80, 128);
    check(result.image_height == 80 && result.image_width == 128, "wrong source image dimensions");
    check(result.boxes.size() == 1, "wrong count after region score filtering");
    check(result.boxes[0].class_id == 0 && std::abs(result.boxes[0].score - 0.9F) < 1e-6F,
          "wrong class or score");
    const auto& box = result.boxes[0];
    check(box.x_min == 0 && box.y_min == 15 && box.x_max == 57 && box.y_max == 49,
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
    test_resize_policy();
    test_downsampling();
    test_box_score_threshold_uses_full_precision();
    test_decode();
}
