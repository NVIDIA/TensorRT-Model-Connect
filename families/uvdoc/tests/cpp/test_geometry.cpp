/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/uvdoc/runtime/geometry.h"

#include <cmath>
#include <iostream>
int main() {
    using namespace trtmc::uvdoc;
    int errors = 0;
    auto check = [&](bool ok) {
        if (!ok)
            ++errors;
    };
    std::vector<float> rgb(5 * 7 * 3);
    for (int y = 0; y < 5; ++y)
        for (int x = 0; x < 7; ++x) {
            rgb[(y * 7 + x) * 3] = x / 6.0F;
            rgb[(y * 7 + x) * 3 + 1] = y / 4.0F;
            rgb[(y * 7 + x) * 3 + 2] = .25F;
        }
    const std::vector<float> identity{-1, 1, -1, 1, -1, -1, 1, 1};
    auto actual = rectify(rgb, 5, 7, identity, 2, 2);
    for (size_t index = 0; index < rgb.size(); ++index)
        check(std::abs(actual[index] - rgb[index]) < 1e-6F);
    auto center = rectify(rgb, 5, 7, std::vector<float>(8, 0), 2, 2);
    check(center[0] == .5F && center[1] == .5F && center[2] == .25F);
    auto outside = rectify(rgb, 5, 7, std::vector<float>(8, 3), 2, 2);
    for (auto value : outside)
        check(value == 0);
    const auto input = predictor_input(rgb, 5, 7);
    check(input.size() == 3 * 712 * 488 && input[0] == .25F && input[2 * 712 * 488] == 0 &&
          input.back() == 1);
    if (errors)
        std::cerr << errors << " UVDoc geometry checks failed\n";
    return errors ? 1 : 0;
}
