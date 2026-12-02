/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/owlvit/runtime/image_preprocess_seam.h"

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
    if (!std::isfinite(actual) || !std::isfinite(expected) ||
        std::fabs(actual - expected) > tolerance) {
        std::cerr << "FAIL: " << name << " actual=" << actual << " expected=" << expected << '\n';
        ++g_failures;
    }
}

trtmc::OwlViTPreprocessConfig base_config() {
    trtmc::OwlViTPreprocessConfig config;
    config.input_image_h = 224;
    config.input_image_w = 224;
    return config;
}

void test_resize_preserves_the_full_rectangular_source() {
    const auto config = base_config();
    for (const auto shape : {trtmc::compute_owlvit_resize_shape(300, 400, config),
                             trtmc::compute_owlvit_resize_shape(400, 300, config),
                             trtmc::compute_owlvit_resize_shape(224, 224, config)}) {
        check(shape.height == 224 && shape.width == 224, "direct resize uses both target axes");
    }
}

void test_resize_matches_pillow_bicubic_pixels() {
    auto config = base_config();
    config.input_image_h = config.input_image_w = 3;
    config.image_mean = {0, 0, 0};
    config.image_std = {1, 1, 1};
    std::vector<float> source(24);
    for (std::size_t index = 0; index < source.size(); ++index)
        source[index] = static_cast<float>(index * 10) / 255.0F;
    // Pillow RGB resize of the 2x4 source to 3x3, BICUBIC; planar channel order.
    const std::vector<int> expected = {0,  37, 76, 66, 105, 144, 134, 173, 212,
                                       8,  47, 86, 76, 115, 154, 144, 183, 222,
                                       18, 57, 96, 86, 125, 164, 154, 193, 232};
    const auto result = trtmc::preprocess_owlvit_image(source.data(), 2, 4, config);
    check(result.size() == expected.size(), "Pillow golden output shape");
    if (result.size() != expected.size())
        return;
    for (std::size_t index = 0; index < expected.size(); ++index)
        check_close(result[index], static_cast<float>(expected[index]) / 255.0F, 1e-7F,
                    "direct bicubic resize matches Pillow");
}

void test_fractional_float_rgb_matches_pillow_byte_conversion() {
    auto config = base_config();
    config.input_image_h = config.input_image_w = 3;
    config.image_mean = {0, 0, 0};
    config.image_std = {1, 1, 1};
    std::vector<float> pixels(2 * 4 * 3, 0.5F);
    const auto output = trtmc::preprocess_owlvit_image(pixels.data(), 2, 4, config);
    check(output.size() == 27, "fractional image shape");
    if (output.size() != 27)
        return;
    for (const auto value : output)
        check_close(value, 127.0F / 255, 1e-7F, "fractional RGB truncates to Pillow byte 127");
    config.input_image_h = config.input_image_w = 16;
    pixels.resize(16 * 16 * 3);
    for (size_t i = 0; i < 256; ++i)
        for (size_t c = 0; c < 3; ++c)
            pixels[i * 3 + c] = static_cast<float>(i) / 255;
    const auto roundtrip = trtmc::preprocess_owlvit_image(pixels.data(), 16, 16, config);
    check(roundtrip.size() == 16U * 16U * 3U, "round-trip image shape");
    if (roundtrip.size() != 16U * 16U * 3U)
        return;
    for (size_t i = 0; i < 256; ++i)
        check_close(roundtrip[i], static_cast<float>(i) / 255, 1e-7F,
                    "decoded RGB bytes round trip exactly");
}

void test_normalisation_is_per_channel() {
    // A flat image cannot tell interleaved from planar, so each channel gets
    // its own value and its own statistics.
    auto config = base_config();
    config.input_image_h = 224;
    config.input_image_w = 224;
    config.image_mean = {0.1F, 0.2F, 0.3F};
    config.image_std = {0.5F, 0.25F, 0.125F};
    std::vector<float> pixels(static_cast<std::size_t>(224) * 224 * 3);
    for (std::size_t pixel = 0; pixel < 224U * 224U; ++pixel) {
        pixels[pixel * 3] = 0.6F;
        pixels[pixel * 3 + 1] = 0.4F;
        pixels[pixel * 3 + 2] = 0.8F;
    }
    const auto values = trtmc::preprocess_owlvit_image(pixels.data(), 224, 224, config);
    const std::size_t plane = 224U * 224U;
    check(values.size() == 3 * plane, "normalized image shape");
    if (values.size() != 3 * plane)
        return;
    check_close(values[0], (0.6F - 0.1F) / 0.5F, 2e-2F, "red channel normalised");
    check_close(values[plane], (0.4F - 0.2F) / 0.25F, 2e-2F, "green channel normalised");
    check_close(values[2 * plane], (0.8F - 0.3F) / 0.125F, 2e-2F, "blue channel normalised");
}

void test_invalid_input_is_refused() {
    auto config = base_config();
    bool threw = false;
    try {
        trtmc::preprocess_owlvit_image(nullptr, 224, 224, config);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "a null image is refused");

    threw = false;
    config.image_std = {1.0F, 0.0F, 1.0F};
    std::vector<float> pixels(3U * 4U * 4U, 0.5F);
    try {
        trtmc::preprocess_owlvit_image(pixels.data(), 4, 4, config);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "a zero standard deviation is refused");
}

void test_source_image_budget() {
    const auto config = base_config();
    for (const auto shape : {trtmc::compute_owlvit_resize_shape(4096, 4096, config),
                             trtmc::compute_owlvit_resize_shape(8192, 2048, config),
                             trtmc::compute_owlvit_resize_shape(2048, 8192, config)})
        check(shape.height == 224 && shape.width == 224, "source limits include exact boundaries");

    float sentinel = 0.5F;
    for (const auto shape :
         {trtmc::OwlViTResizeShape{4096, 4097}, trtmc::OwlViTResizeShape{8193, 1},
          trtmc::OwlViTResizeShape{1, 8193}}) {
        bool rejected = false;
        try {
            // Rejection must precede any read from the deliberately short input.
            trtmc::preprocess_owlvit_image(&sentinel, shape.height, shape.width, config);
        } catch (const std::invalid_argument& error) {
            rejected = std::string(error.what()).find("limit") != std::string::npos;
        }
        check(rejected, "source budget rejects before image allocation or reads");
    }
    bool rejected = false;
    try {
        trtmc::validate_owlvit_source_image_size(std::numeric_limits<std::int64_t>::max(),
                                                 std::numeric_limits<std::int64_t>::max());
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    check(rejected, "oversized dimensions reject before multiplication");
}

} // namespace

int main() {
    test_resize_preserves_the_full_rectangular_source();
    test_resize_matches_pillow_bicubic_pixels();
    test_fractional_float_rgb_matches_pillow_byte_conversion();
    test_normalisation_is_per_channel();
    test_invalid_input_is_refused();
    test_source_image_budget();
    if (g_failures == 0)
        std::cout << "owlvit image preprocess seam: all checks passed\n";
    return g_failures == 0 ? 0 : 1;
}
