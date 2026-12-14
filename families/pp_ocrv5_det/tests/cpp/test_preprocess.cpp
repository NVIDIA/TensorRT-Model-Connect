/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/pp_ocrv5_det/runtime/preprocess.h"

#include <iostream>
#include <limits>
int main() {
    using namespace trtmc;
    constexpr size_t area = 960 * 960;
    std::vector<uint8_t> pixels(3 * area);
    for (size_t i = 0; i < area; ++i) {
        pixels[3 * i] = 255;
        pixels[3 * i + 1] = 128;
        pixels[3 * i + 2] = 0;
    }
    internal::ImageView image{
        pixels.data(), pixels.size(), 960, 960, 3, internal::ImageFormat::UInt8};
    auto output = pp_ocrv5_det::preprocess(image);
    int errors = 0;
    auto check = [&](bool ok) {
        if (!ok)
            ++errors;
    };
    check(std::abs(output[0] - (0 - 0.485F) / 0.229F) < 1e-6F);
    check(std::abs(output[area] - (128.0F / 255 - 0.456F) / 0.224F) < 1e-6F);
    check(std::abs(output[2 * area] - (1 - 0.406F) / 0.225F) < 1e-6F);
    std::vector<float> floats(pixels.size());
    for (size_t i = 0; i < floats.size(); ++i)
        floats[i] = pixels[i] / 255.0F;
    auto from_float = pp_ocrv5_det::preprocess({floats.data(), floats.size() * sizeof(float), 960,
                                                960, 3, internal::ImageFormat::Float32});
    check(output == from_float);
    auto rejects = [&](auto fn) {
        bool failed = false;
        try {
            fn();
        } catch (const std::invalid_argument&) {
            failed = true;
        }
        check(failed);
    };
    image.height = 959;
    rejects([&] { pp_ocrv5_det::preprocess(image); });
    floats[0] = std::numeric_limits<float>::quiet_NaN();
    rejects([&] {
        pp_ocrv5_det::preprocess({floats.data(), floats.size() * sizeof(float), 960, 960, 3,
                                  internal::ImageFormat::Float32});
    });
    if (errors)
        std::cerr << errors << " preprocessing checks failed\n";
    return errors ? 1 : 0;
}
