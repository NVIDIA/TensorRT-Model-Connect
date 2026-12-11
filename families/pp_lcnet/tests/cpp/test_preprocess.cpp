/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/pp_lcnet/runtime/preprocess.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {

constexpr int kPlane = 224 * 224;

struct Sample {
    int y;
    int x;
    std::array<int, 3> bgr;
};

void check_resize(int height, int width, const std::array<Sample, 4>& expected) {
    std::vector<float> source(static_cast<std::size_t>(height) * width * 3);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            for (int c = 0; c < 3; ++c)
                source[(y * width + x) * 3 + c] = ((x * 17 + y * 11 + c * 71) % 256) / 255.0F;
        }
    }
    const auto values = trtmc::pp_lcnet::preprocess(source.data(), height, width);
    constexpr std::array mean{0.485F, 0.456F, 0.406F};
    constexpr std::array stddev{0.229F, 0.224F, 0.225F};
    for (const auto& sample : expected) {
        for (int c = 0; c < 3; ++c) {
            const auto index = c * kPlane + sample.y * 224 + sample.x;
            const float want = (sample.bgr[c] / 255.0F - mean[c]) / stddev[c];
            if (std::abs(values.at(index) - want) >= 1e-6F)
                throw std::runtime_error("PP-LCNet antialiased resize drifted from the reference");
        }
    }
}

void check_rejects(const float* pixels, int height, int width, std::string_view expected) {
    try {
        (void)trtmc::pp_lcnet::preprocess(pixels, height, width);
    } catch (const std::invalid_argument& error) {
        if (error.what() != expected)
            throw;
        return;
    }
    throw std::runtime_error("PP-LCNet preprocessing accepted an invalid image");
}

} // namespace

int main() {
    constexpr int height = 256;
    constexpr int width = 288;
    constexpr int plane = 224 * 224;
    std::vector<float> pixels(height * width * 3, 0.0F);
    for (int y = 16; y < 240; ++y) {
        for (int x = 32; x < 256; ++x) {
            const auto offset = (y * width + x) * 3;
            pixels[offset] = 1.0F;
            pixels[offset + 1] = 128.0F / 255.0F;
        }
    }
    const auto values = trtmc::pp_lcnet::preprocess(pixels.data(), height, width);
    const float expected[] = {
        -0.485F / 0.229F,
        (128.0F / 255.0F - 0.456F) / 0.224F,
        (1.0F - 0.406F) / 0.225F,
    };
    if (values.size() != 3 * plane)
        throw std::runtime_error("PP-LCNet preprocessing returned the wrong shape");
    for (int c = 0; c < 3; ++c) {
        const auto first = values.begin() + c * plane;
        if (!std::all_of(first, first + plane, [value = expected[c]](float actual) {
                return std::abs(actual - value) < 1e-6F;
            }))
            throw std::runtime_error("PP-LCNet crop, channel order or normalization changed");
    }

    // BGR bytes sampled from Transformers 5.16.1 and Torchvision 0.26.0.
    // The 105-pixel margin still starts at 52. Sample a fixed-point rounding boundary.
    check_resize(448, 576,
                 {{{0, 0, {215, 145, 74}},
                   {0, 223, {198, 127, 56}},
                   {223, 0, {157, 86, 45}},
                   {99, 12, {175, 104, 34}}}});
    check_resize(89, 123,
                 {{{0, 0, {66, 185, 180}},
                   {0, 223, {104, 33, 218}},
                   {223, 0, {150, 79, 53}},
                   {112, 111, {126, 55, 240}}}});

    // The longer edge becomes 331, so the 107-pixel crop margin starts at 53.
    check_resize(448, 579,
                 {{{0, 0, {179, 173, 102}},
                   {0, 223, {219, 148, 77}},
                   {223, 0, {185, 114, 43}},
                   {112, 111, {68, 124, 182}}}});
    check_resize(579, 448,
                 {{{0, 0, {112, 41, 223}},
                   {0, 223, {91, 48, 205}},
                   {223, 0, {50, 198, 164}},
                   {112, 111, {194, 123, 52}}}});
    // The resized width of 256.5 rounds to 256 before cropping.
    check_resize(512, 513,
                 {{{0, 0, {44, 215, 144}},
                   {0, 223, {202, 131, 60}},
                   {223, 0, {72, 121, 186}},
                   {112, 111, {131, 60, 173}}}});

    constexpr std::string_view invalid_pixel = "PP-LCNet expects finite RGB pixels in [0, 1]";
    pixels.front() = std::numeric_limits<float>::quiet_NaN();
    check_rejects(pixels.data(), height, width, invalid_pixel);
    pixels.front() = 1.0001F;
    check_rejects(pixels.data(), height, width, invalid_pixel);
    pixels.front() = -0.001F;
    check_rejects(pixels.data(), height, width, invalid_pixel);
    // This valid RGB input exceeds the cropped intermediate's pixel limit.
    constexpr int oversized_height = 75000;
    const std::vector<float> oversized(oversized_height * 3, 0.0F);
    check_rejects(oversized.data(), oversized_height, 1,
                  "PP-LCNet image is empty or exceeds the preprocessing limit");
}
