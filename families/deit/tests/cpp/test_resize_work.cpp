/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/deit/runtime/image_preprocess.h"

#include <cmath>
#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
std::size_t byte_conversions = 0;
}

extern "C" long __real_lroundf(float value);

extern "C" long __wrap_lroundf(float value) {
    ++byte_conversions;
    return __real_lroundf(value);
}

int main() {
    constexpr int width = 65536;
    constexpr int crop_size = 384;
    const std::vector<float> source(3 * width, 0.5F);
    const trtmc::DeitPreprocessConfig config{
        crop_size, crop_size, {0.5F, 0.5F, 0.5F}, {1.0F, 1.0F, 1.0F}};
    const auto output = trtmc::preprocess_deit_image(source.data(), 1, width, config);
    if (output.size() != 3 * crop_size * crop_size)
        throw std::runtime_error("DeiT wide resize returned the wrong shape");
    for (float value : output) {
        if (!(std::abs(value - (128.0F / 255.0F - 0.5F)) <= 1e-6F))
            throw std::runtime_error("DeiT wide resize changed a constant image");
    }
    if (byte_conversions != source.size()) {
        std::cerr << "Expected " << source.size() << " source conversions, got " << byte_conversions
                  << '\n';
        return 1;
    }
}
