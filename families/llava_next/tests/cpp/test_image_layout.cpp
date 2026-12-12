/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/llava_next/runtime/image_layout.h"

#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

using namespace trtmc::llava_next;

namespace {
void check(bool condition) {
    if (!condition)
        throw std::runtime_error("Unexpected LLaVA-NeXT image layout");
}
} // namespace

int main() {
    const std::array<GridSize, 5> grids{{{4, 8}, {8, 4}, {8, 8}, {12, 4}, {4, 12}}};
    const auto square = image_layout(7, 7, 4, 2, {grids.data(), grids.size()});
    check(square.canvas.height == 8 && square.canvas.width == 8);
    check(square.feature_count() == 24);

    const auto landscape = image_layout(3, 5, 4, 2, {grids.data(), grids.size()});
    check(landscape.canvas.height == 4 && landscape.canvas.width == 8);
    check(landscape.feature_count() == 14);
    const std::vector<float> values{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
    const std::vector<float> newline{-1};
    const auto packed =
        pack_features(landscape, {values.data(), values.size()}, {newline.data(), newline.size()});
    check(packed == std::vector<float>{0, 1, 2, 3, 4, 5, 8, 9, -1, 6, 7, 10, 11, -1});

    const auto cropped = image_layout(10, 100, 4, 2, {grids.data(), grids.size()});
    check(cropped.canvas.height == 4 && cropped.canvas.width == 12);
    check(cropped.top == 1 && cropped.bottom == 1 && cropped.feature_count() == 4);

    std::vector<float> rgb(3 * 5 * 3, 1);
    const auto pixels = preprocess_image(landscape, {rgb.data(), rgb.size()});
    check(pixels.size() == 3 && pixels[0].size() == 3 * 4 * 4);
    check(pixels[0][0] > 1 && pixels[2][3] < -1);
    const auto portrait = image_layout(9, 2, 4, 2, {grids.data(), grids.size()});
    std::vector<float> mixed_axes(54);
    for (int i = 0; i < 54; ++i)
        mixed_axes[i] = static_cast<float>((73 * i + 17 * (i / 3)) % 256) / 255.0F;
    const auto base = preprocess_image(portrait, {mixed_axes.data(), mixed_axes.size()}).front();
    constexpr std::array<int, 16> pillow_red{119, 143, 192, 216, 153, 142, 121, 110,
                                             51,  68,  104, 121, 177, 186, 204, 213};
    for (std::size_t i = 0; i < pillow_red.size(); ++i) {
        auto reconstructed = std::lround((base[i] * 0.26862954F + 0.48145466F) * 255.0F);
        check(reconstructed == pillow_red[i]);
    }
    constexpr std::array<GridSize, 2> default_grids{{{336, 672}, {672, 336}}};
    const auto rounding =
        image_layout(19, 76, 336, 14, {default_grids.data(), default_grids.size()});
    const std::vector<float> white(19 * 76 * 3, 1.0F);
    const auto resized = preprocess_image(rounding, {white.data(), white.size()});
    check(resized[1][82 * 336] < -1.0F);
    check(resized[1][83 * 336] > 1.0F);
    rgb[0] = std::numeric_limits<float>::quiet_NaN();
    try {
        preprocess_image(landscape, {rgb.data(), rgb.size()});
        check(false);
    } catch (const std::invalid_argument&) {
    }
}
