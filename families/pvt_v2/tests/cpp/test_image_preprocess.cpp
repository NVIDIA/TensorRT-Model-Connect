/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/pvt_v2/runtime/image_preprocess.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

int g_failures = 0;

void check(bool condition, const char* name) {
    if (!condition) {
        std::cerr << "FAIL: " << name << '\n';
        ++g_failures;
    }
}

void check_close(float actual, float expected, float tolerance, const char* name) {
    if (!std::isfinite(actual) || std::fabs(actual - expected) > tolerance) {
        std::cerr << "FAIL: " << name << " actual=" << actual << " expected=" << expected << '\n';
        ++g_failures;
    }
}

trtmc::PvtV2PreprocessConfig base_config(std::int32_t side) {
    trtmc::PvtV2PreprocessConfig config;
    config.input_image_h = side;
    config.input_image_w = side;
    config.resample = trtmc::PvtV2Resample::kBilinear;
    return config;
}

std::vector<float> vertical_bands(std::int32_t height, std::int32_t width, std::int32_t boundary) {
    std::vector<float> pixels(static_cast<std::size_t>(height) * width * 3U);
    for (std::int32_t y = 0; y < height; ++y) {
        for (std::int32_t x = 0; x < width; ++x) {
            const float value = x < boundary ? 0.0F : 1.0F;
            for (std::int32_t c = 0; c < 3; ++c)
                pixels[(static_cast<std::size_t>(y) * width + x) * 3U + c] = value;
        }
    }
    return pixels;
}

void test_a_wide_image_is_squashed_not_cropped() {
    // Squashing a 64x256 image to 32x32 puts the boundary at column 8.
    // Scaling the short edge and center-cropping would discard the black band.
    const auto config = base_config(32);
    const auto pixels = vertical_bands(64, 256, 64);
    const auto out = trtmc::preprocess_pvt_v2_image(pixels.data(), 64, 256, config);
    check(out.size() == 3U * 32U * 32U, "output is CHW at the configured size");

    const auto at = [&](std::int32_t c, std::int32_t y, std::int32_t x) {
        return out[static_cast<std::size_t>(c) * 32U * 32U + static_cast<std::size_t>(y) * 32U + x];
    };
    // mean 0.5, std 0.5: a 0.0 pixel becomes -1 and a 1.0 pixel becomes +1.
    check_close(at(0, 16, 2), -1.0F, 1e-3F, "the left edge survives the squash");
    check_close(at(0, 16, 29), 1.0F, 1e-3F, "the right edge survives the squash");
    check_close(at(0, 16, 6), -1.0F, 1e-3F, "the black band spans about one quarter");
    check_close(at(0, 16, 10), 1.0F, 1e-3F, "the boundary stays off center");
}

void test_bilinear_and_bicubic_are_different_filters() {
    // Interpolation modes must remain distinguishable across high-contrast edges.
    auto bilinear = base_config(16);
    auto bicubic = base_config(16);
    bicubic.resample = trtmc::PvtV2Resample::kBicubic;

    const auto pixels = vertical_bands(64, 64, 32);
    const auto a = trtmc::preprocess_pvt_v2_image(pixels.data(), 64, 64, bilinear);
    const auto b = trtmc::preprocess_pvt_v2_image(pixels.data(), 64, 64, bicubic);
    check(a.size() == b.size(), "both filters produce the same shape");

    float worst = 0.0F;
    for (std::size_t index = 0; index < a.size(); ++index)
        worst = std::max(worst, std::fabs(a[index] - b[index]));
    check(worst > 1e-3F, "bilinear and bicubic are not the same filter");

    // Only the cubic kernel has negative lobes, so only it can overshoot past
    // the input range. The bilinear output is a convex combination and cannot.
    float bilinear_max = -1e9F;
    for (float value : a)
        bilinear_max = std::max(bilinear_max, value);
    check(bilinear_max <= 1.0F + 1e-4F, "bilinear never overshoots its input range");
}

void test_a_flat_image_is_unchanged_by_either_filter() {
    // Both kernels are normalised to sum to one, so a constant field resizes
    // to the same constant. This catches a mis-normalised weight table, which
    // would otherwise show up only as a slight overall brightness shift.
    for (auto resample : {trtmc::PvtV2Resample::kBilinear, trtmc::PvtV2Resample::kBicubic}) {
        auto config = base_config(8);
        config.resample = resample;
        config.image_mean = {0.0F, 0.0F, 0.0F};
        config.image_std = {1.0F, 1.0F, 1.0F};
        std::vector<float> pixels(static_cast<std::size_t>(40) * 40 * 3U, 0.6F);
        const auto out = trtmc::preprocess_pvt_v2_image(pixels.data(), 40, 40, config);
        for (float value : out)
            check_close(value, 0.6F, 3e-3F, "a flat field survives the resize");
    }
}

void test_normalisation_is_per_channel() {
    auto config = base_config(4);
    config.image_mean = {0.0F, 0.5F, 1.0F};
    config.image_std = {1.0F, 0.5F, 2.0F};
    std::vector<float> pixels(3U * 4U * 4U, 1.0F);
    const auto out = trtmc::preprocess_pvt_v2_image(pixels.data(), 4, 4, config);
    const auto plane = static_cast<std::size_t>(16);
    check_close(out[0], 1.0F, 1e-5F, "channel 0 uses its own mean and deviation");
    check_close(out[plane], 1.0F, 1e-5F, "channel 1 uses its own mean and deviation");
    check_close(out[2 * plane], 0.0F, 1e-5F, "channel 2 uses its own mean and deviation");
}

void test_invalid_input_is_refused() {
    auto config = base_config(4);
    bool threw = false;
    try {
        trtmc::preprocess_pvt_v2_image(nullptr, 4, 4, config);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "a null image is refused");

    threw = false;
    config.image_std = {1.0F, 0.0F, 1.0F};
    std::vector<float> pixels(3U * 4U * 4U, 0.5F);
    try {
        trtmc::preprocess_pvt_v2_image(pixels.data(), 4, 4, config);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "a zero standard deviation is refused");

    threw = false;
    config = base_config(4);
    config.resample = static_cast<trtmc::PvtV2Resample>(0); // NEAREST
    try {
        trtmc::preprocess_pvt_v2_image(pixels.data(), 4, 4, config);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "an unsupported filter is refused rather than approximated");
}

void test_nonfinite_sample_is_refused() {
    auto config = base_config(1);
    const float pixels[] = {0.0F, std::numeric_limits<float>::quiet_NaN(), 0.0F};
    bool rejected = false;
    try {
        trtmc::preprocess_pvt_v2_image(pixels, 1, 1, config);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    check(rejected, "nonfinite input is refused before converting to bytes");
}

void test_oversized_target_is_refused() {
    const auto config = base_config(225);
    bool rejected = false;
    try {
        trtmc::validate_pvt_v2_preprocess(config);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    check(rejected, "oversized targets are rejected before resampling");
}

void test_pillow_orders_portrait_passes() {
    auto config = base_config(4);
    config.image_mean = {0.0F, 0.0F, 0.0F};
    config.image_std = {1.0F, 1.0F, 1.0F};
    std::vector<float> pixels;
    for (const int value : {7,  20, 59,  124, 215, 76, 219, 132, 71, 36, 27,
                            44, 87, 156, 251, 116, 7,  180, 123, 92, 87}) {
        pixels.insert(pixels.end(), 3, value / 255.0F);
    }
    const auto result = trtmc::preprocess_pvt_v2_image(pixels.data(), 7, 3, config);
    // Pillow 13.0.0 bilinear, one 7x3 -> 4x4 resize. Horizontal-first gives 99.
    check_close(result[6], 98.0F / 255.0F, 1e-7F, "portrait resize rounds the vertical pass first");
}

} // namespace

int main() {
    test_a_wide_image_is_squashed_not_cropped();
    test_bilinear_and_bicubic_are_different_filters();
    test_a_flat_image_is_unchanged_by_either_filter();
    test_normalisation_is_per_channel();
    test_invalid_input_is_refused();
    test_nonfinite_sample_is_refused();
    test_oversized_target_is_refused();
    test_pillow_orders_portrait_passes();
    if (g_failures == 0)
        std::cout << "pvt_v2 image preprocess: all checks passed\n";
    return g_failures == 0 ? 0 : 1;
}
