/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/ernie4_5_vl_moe/runtime/media.h"

#include <algorithm>
#include <array>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
using namespace trtmc::ernie4_5_vl_moe;
using trtmc::internal::ImageFormat;

void requirements() {
    const auto image = resize_shape({224, 392}, false, 4096);
    const auto video = resize_shape({252, 336}, true, 4096);
    const auto thin = resize_shape({10, 100}, false, 4096);
    if (thin.height != 28 || thin.width != 196)
        throw std::runtime_error("Thin images must select the upscale branch before clamping");
    const auto narrow = resize_shape({127, 21}, false, 16);
    if (narrow.height != 112 || narrow.width != 28)
        throw std::runtime_error("Downscaling must preserve a minimum patch on both axes");
    if (image.height != 224 || image.width != 392 || video.height != 420 || video.width != 560)
        throw std::runtime_error("Unexpected reference resize geometry");

    std::vector<uint8_t> planes(56 * 56 * 3);
    for (int y = 0; y < 56; ++y)
        for (int x = 0; x < 56; ++x) {
            planes[(y * 56 + x) * 3] = static_cast<uint8_t>(x / 14 * 85);
            planes[(y * 56 + x) * 3 + 1] = static_cast<uint8_t>(y / 14 * 85);
            planes[(y * 56 + x) * 3 + 2] = 255;
        }
    const auto patches =
        frame_patches({planes.data(), planes.size(), 56, 56, 3, ImageFormat::UInt8}, {56, 56});
    if (patches.rows != 4 || patches.columns != 4 || patches.values.size() != 16 * 588)
        throw std::runtime_error("Unexpected ERNIE VL patch shape");

    // Patch order within every 2x2 block is top-left, top-right, bottom-left, bottom-right.
    constexpr std::array<std::size_t, 5> row_coordinate{0, 0, 1, 1, 0};
    constexpr std::array<std::size_t, 5> column_coordinate{0, 1, 0, 1, 2};
    for (std::size_t i = 0; i < row_coordinate.size(); ++i) {
        if (patches.phases.at(i * 80) != static_cast<float>(row_coordinate[i]) ||
            patches.phases.at(i * 80 + 20) != static_cast<float>(column_coordinate[i]) ||
            !std::equal(patches.phases.begin() + i * 80, patches.phases.begin() + i * 80 + 40,
                        patches.phases.begin() + i * 80 + 40))
            throw std::runtime_error("Vision phases must match the patch coordinates");
    }
    // Transformers float32 CLIP normalization converted to BF16, for [0,0,255].
    if (patches.values[0] != 0xBFE5 || patches.values[196] != 0xBFE0 ||
        patches.values[392] != 0x4009)
        throw std::runtime_error("Expected channel-first BF16 patch values");
}

void rejects_nonfinite_pixel() {
    const float value = std::numeric_limits<float>::quiet_NaN();
    try {
        (void)frame_patches({&value, sizeof(value), 1, 1, 1, ImageFormat::Float32}, {56, 56});
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("Non-finite pixel reached the vision pipeline");
}
} // namespace

int main() {
    try {
        requirements();
        rejects_nonfinite_pixel();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
