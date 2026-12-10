/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/udop/runtime/image_preprocess.h"

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

using trtmc::internal::ImageFormat;
using trtmc::internal::ImageView;
using trtmc::udop::resize_bilinear;
using trtmc::udop::to_rgb8;

void resize_case(int width, int height, int out_width, int out_height,
                 const std::vector<std::uint8_t>& expected) {
    std::vector<std::uint8_t> rgb(static_cast<std::size_t>(width) * height * 3);
    for (std::size_t index = 0; index < rgb.size(); ++index)
        rgb[index] = static_cast<std::uint8_t>(index * 73 + 33);
    if (resize_bilinear(rgb.data(), height, width, out_height, out_width) != expected)
        throw std::runtime_error("UDOP resize differs from Pillow 13.0.0");
}

} // namespace

int main() {
    try {
        // RGB ramps rendered with Pillow 13.0.0 Resampling.BILINEAR.
        resize_case(9, 3, 3, 2,
                    {174, 123, 116, 123, 168, 141, 134, 107, 156, 118, 167, 140, 133, 106, 151, 158,
                     151, 100});
        resize_case(3, 11, 2, 2, {134, 137, 142, 144, 136, 132, 132, 138, 123, 141, 132, 131});
        resize_case(2, 2, 3, 4, {33,  106, 179, 143, 88,  161, 252, 69,  142, 79,  88,  161,
                                 157, 102, 143, 234, 115, 124, 170, 51,  124, 184, 129, 106,
                                 197, 206, 87,  215, 32,  105, 197, 142, 87,  178, 251, 68});
        const std::uint8_t gray[]{24, 228};
        const ImageView gray_view{gray, sizeof(gray), 1, 2, 1, ImageFormat::UInt8};
        if (to_rgb8(gray_view) != std::vector<std::uint8_t>{24, 24, 24, 228, 228, 228})
            throw std::runtime_error("UDOP grayscale conversion differs from Pillow");
        const std::uint8_t rgba[]{10, 50, 90, 0, 89, 12, 25, 255};
        const ImageView rgba_view{rgba, sizeof(rgba), 1, 2, 4, ImageFormat::UInt8};
        if (to_rgb8(rgba_view) != std::vector<std::uint8_t>{10, 50, 90, 89, 12, 25})
            throw std::runtime_error("UDOP RGBA conversion differs from Pillow");
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
