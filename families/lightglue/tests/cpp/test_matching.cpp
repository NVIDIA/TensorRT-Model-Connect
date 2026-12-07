/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "matching.h"
#include "preprocess.h"

#include <array>
#include <iostream>
#include <limits>

int main() {
    using namespace trtmc::lightglue;
    using trtmc::internal::ImageFormat;
    const std::array<unsigned char, 6> rgb{255, 0, 0, 0, 255, 0};
    const auto resized = grayscale({rgb.data(), rgb.size(), 1, 2, 3, ImageFormat::UInt8});
    if (resized.size() != kHeight * kWidth || std::abs(resized.front() - 0.2989F) > 1e-6F ||
        std::abs(resized.back() - 0.587F) > 1e-6F || round_byte(3.5F) != 4 ||
        round_byte(4.5F) != 5) {
        std::cerr << "RGB resize or grayscale conversion is incorrect\n";
        return 1;
    }
    const std::array<unsigned char, 6> mixed{128, 128, 128, 255, 0, 0};
    const auto mixed_gray = grayscale({mixed.data(), mixed.size(), 1, 2, 3, ImageFormat::UInt8});
    const auto expected_gray = (128.0F / 255.0F) * (0.2989F + 0.587F + 0.114F);
    if (std::abs(mixed_gray.front() - expected_gray) > 1e-6F) {
        std::cerr
            << "A gray pixel in a color image did not use the reference grayscale transform\n";
        return 1;
    }
    const std::array<float, 6> float_rgb{0.25F, 0.25F, 0.25F, 0.90F, 0.50F, 1.0F};
    const std::array<unsigned char, 6> byte_rgb{63, 63, 63, 229, 127, 255};
    if (grayscale({float_rgb.data(), sizeof(float_rgb), 1, 2, 3, ImageFormat::Float32}) !=
        grayscale({byte_rgb.data(), byte_rgb.size(), 1, 2, 3, ImageFormat::UInt8})) {
        std::cerr << "Normalized float RGB does not match its Pillow byte input\n";
        return 1;
    }
    const float nan = std::numeric_limits<float>::quiet_NaN();
    for (float invalid_value : {nan, -0.01F, 1.01F}) {
        const std::array<float, 3> invalid_rgb{0, invalid_value, 1};
        bool rejected = false;
        try {
            (void)grayscale(
                {invalid_rgb.data(), sizeof(invalid_rgb), 1, 1, 3, ImageFormat::Float32});
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        if (!rejected) {
            std::cerr << "Out-of-range or nonfinite pixel was accepted\n";
            return 1;
        }
    }
    std::array<float, 2> values{1e30F, -1e30F};
    normalize(values);
    if (std::abs(values[0] - 0.70710678F) > 1e-6F || std::abs(values[1] + 0.70710678F) > 1e-6F) {
        std::cerr << "FP32 squared norm overflowed\n";
        return 1;
    }
    std::array<float, 2> tiny{1e-22F, 0.0F};
    normalize(tiny);
    if (std::abs(tiny[0] - 1e-10F) > 1e-15F || tiny[1] != 0) {
        std::cerr << "Normalization epsilon was not applied\n";
        return 1;
    }
    const std::array<float, 6> scores{0.9F, 0.4F, 0.1F, 0.9F, 0.8F, 0.95F};
    const auto matches = mutual_matches(scores, 2, 3, 0.5F);
    if (matches.size() != 2 || matches[0].row != 0 || matches[0].column != 0 ||
        matches[1].row != 1 || matches[1].column != 2 || matches[1].score != 0.95F) {
        std::cerr << "Mutual assignment or stable tie-breaking is incorrect\n";
        return 1;
    }
    if (!mutual_matches(scores, 2, 3, 0.95F).empty()) {
        std::cerr << "Confidence threshold must be strict\n";
        return 1;
    }
    auto invalid = scores;
    invalid[2] = std::numeric_limits<float>::quiet_NaN();
    try {
        (void)mutual_matches(invalid, 2, 3, 0.5F);
    } catch (const std::runtime_error&) {
        return 0;
    }
    std::cerr << "Invalid confidence was accepted\n";
    return 1;
}
