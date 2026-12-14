/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/colpali/runtime/pipeline.h"

#include <cmath>
#include <iostream>
int main() {
    std::vector<float> query(256), document(384);
    query[0] = 1;
    query[128 + 1] = 1;
    document[0] = .5F;
    document[128 + 1] = .75F;
    document[256] = -.5F;
    if (std::abs(trtmc::colpali::maxsim(query, document) - 1.25F) > 1e-6F)
        return 1;
    bool rejected = false;
    try {
        trtmc::colpali::maxsim({1}, document);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    if (!rejected)
        return 1;
    std::vector<uint8_t> pixels(448 * 448 * 3, 0);
    pixels[1] = 255;
    pixels[2] = 128;
    trtmc::internal::ImageView image{
        pixels.data(), pixels.size(), 448, 448, 3, trtmc::internal::ImageFormat::UInt8};
    auto x = trtmc::colpali::normalize_image(image);
    if (x[0] != -1 || x[448 * 448] != 1 || std::abs(x[2 * 448 * 448] - 1.F / 255) > 1e-6F)
        return 1;
    image.width = 447;
    rejected = false;
    try {
        trtmc::colpali::normalize_image(image);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    return rejected ? 0 : 1;
}
