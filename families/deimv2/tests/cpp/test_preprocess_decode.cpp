/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/deimv2/runtime/box_decode.h"
#include "families/deimv2/runtime/preprocess.h"

#include <cmath>
#include <iostream>
int main() {
    using namespace trtmc::deimv2;
    int errors = 0;
    auto check = [&](bool ok) {
        if (!ok)
            ++errors;
    };
    const uint8_t rgb[]{255, 128, 0};
    auto pixels = preprocess({rgb, sizeof(rgb), 1, 1, 3, trtmc::internal::ImageFormat::UInt8});
    check(pixels.size() == 3 * 640 * 640 && std::abs(pixels[0] - (1 - .485F) / .229F) < 1e-5F);
    check(std::abs(pixels[640 * 640] - (128.0F / 255 - .456F) / .224F) < 1e-5F);
    check(std::abs(pixels[2 * 640 * 640] - (0 - .406F) / .225F) < 1e-5F);
    const uint8_t pattern[]{0, 0, 0, 255, 0, 0, 10, 0, 0, 200, 0, 0};
    const auto resized =
        preprocess({pattern, sizeof(pattern), 2, 2, 3, trtmc::internal::ImageFormat::UInt8});
    check(std::abs(resized[220 * 640 + 200] - (32.0F / 255 - .485F) / .229F) < 1e-5F);
    const float logits[]{3, 2.5F, -8, -8}, boxes[]{.5F, .5F, .2F, .2F, .1F, .1F, .05F, .05F};
    auto decoded = decode_boxes(logits, boxes, 2, 2, 100, 200, .5F);
    check(decoded.size() == 2 && decoded[0].label == 0 && decoded[1].label == 1);
    if (decoded.size() == 2)
        check(decoded[0].x_min == decoded[1].x_min && std::abs(decoded[0].x_min - 80) < 1e-5F);
    const float equal[]{0, 0};
    const float one[]{.5F, .5F, .2F, .2F};
    check(decode_boxes(equal, one, 1, 2, 100, 200, .5F).empty());
    if (errors)
        std::cerr << errors << " DEIMv2 preprocessing/decode checks failed\n";
    return errors ? 1 : 0;
}
