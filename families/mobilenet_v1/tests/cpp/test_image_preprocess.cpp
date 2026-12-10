/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/mobilenet_v1/runtime/image_preprocess.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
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

trtmc::mobilenet_v1::PreprocessConfig explicit_resize_config(std::int32_t height,
                                                             std::int32_t width) {
    trtmc::mobilenet_v1::PreprocessConfig config;
    config.input_image_h = height;
    config.input_image_w = width;
    config.do_resize = true;
    config.resize_shortest_edge = 0;
    config.resize_height = height;
    config.resize_width = width;
    config.do_center_crop = false;
    config.crop_height = height;
    config.crop_width = width;
    config.do_rescale = true;
    config.rescale_factor = 1.0 / 255.0;
    config.do_normalize = false;
    config.image_mean = {0.0F, 0.0F, 0.0F};
    config.image_std = {1.0F, 1.0F, 1.0F};
    return config;
}

std::vector<float> formula_image(std::int32_t height, std::int32_t width) {
    std::vector<float> pixels(static_cast<std::size_t>(height) * width * 3U);
    for (std::int32_t y = 0; y < height; ++y) {
        for (std::int32_t x = 0; x < width; ++x) {
            for (std::int32_t c = 0; c < 3; ++c) {
                const auto byte = (x * 37 + y * 91 + c * 53 + x * y * 13) % 256;
                pixels[(static_cast<std::size_t>(y) * width + x) * 3U + c] =
                    static_cast<float>(byte) / 255.0F;
            }
        }
    }
    return pixels;
}

// Pillow 13.0.0 output of Image.resize((width, height), Resampling.BILINEAR) on
// formula_image(7, 11) and formula_image(11, 7), interleaved RGB.
const std::vector<int> kPillow4x6 = {
    73,  121, 158, 131, 146, 147, 127, 153, 163, 148, 129, 122, 105, 101, 112, 85,  124, 175,
    145, 141, 119, 146, 136, 127, 148, 138, 123, 130, 110, 152, 149, 153, 113, 113, 104, 115,
    116, 169, 134, 130, 140, 135, 141, 99,  138, 131, 118, 157, 130, 114, 154, 150, 133, 131,
    104, 157, 152, 113, 127, 178, 165, 120, 143, 130, 112, 136, 149, 142, 132, 134, 172, 95,
};

const std::vector<int> kPillow9x5 = {
    30,  83,  136, 102, 155, 208, 175, 166, 107, 66,  65,  118, 84,  137, 190, 97,  150,
    171, 151, 133, 136, 122, 147, 156, 139, 125, 107, 86,  107, 160, 155, 159, 142, 151,
    135, 123, 128, 126, 145, 154, 156, 117, 115, 93,  125, 161, 129, 95,  133, 145, 140,
    163, 113, 117, 123, 147, 138, 141, 109, 100, 79,  132, 136, 173, 119, 97,  141, 122,
    175, 109, 109, 141, 106, 159, 102, 119, 172, 130, 130, 118, 137, 119, 100, 153, 137,
    96,  144, 146, 123, 152, 127, 180, 130, 147, 117, 161, 126, 141, 131, 147, 112, 165,
    160, 142, 141, 108, 161, 149, 152, 116, 169, 143, 148, 127, 143, 129, 157, 146, 166,
    106, 78,  131, 184, 116, 115, 168, 158, 89,  142, 132, 131, 110, 116, 169, 75,
};

const std::vector<int> kPillow2x6VerticalFirst = {
    104, 146, 130, 130, 143, 144, 136, 136, 140, 150, 120, 145, 143, 139, 137, 140, 105, 147,
    128, 123, 152, 143, 111, 150, 141, 112, 161, 128, 116, 146, 139, 122, 110, 132, 102, 140,
};

void check_against_pillow(std::int32_t source_h, std::int32_t source_w, std::int32_t height,
                          std::int32_t width, const std::vector<int>& golden, const char* name) {
    const auto source = formula_image(source_h, source_w);
    const auto out = trtmc::mobilenet_v1::preprocess_image(source.data(), source_h, source_w,
                                                           explicit_resize_config(height, width));
    const auto plane = static_cast<std::size_t>(height) * width;
    bool exact = out.size() == 3U * plane && golden.size() == 3U * plane;
    for (std::size_t index = 0; exact && index < plane; ++index) {
        for (std::size_t c = 0; c < 3U; ++c) {
            const auto byte = static_cast<long>(std::lround(out[c * plane + index] * 255.0F));
            exact = exact && byte == golden[index * 3U + c];
        }
    }
    check(exact, name);
}

void test_bilinear_matches_pillow_byte_for_byte() {
    check_against_pillow(7, 11, 4, 6, kPillow4x6, "a shrink matches Pillow's bilinear bytes");
    check_against_pillow(7, 11, 9, 5, kPillow9x5,
                         "a mixed grow/shrink matches Pillow's bilinear bytes");
    check_against_pillow(11, 7, 2, 6, kPillow2x6VerticalFirst,
                         "a tall shrink runs Pillow 13's vertical pass first");
}

void test_shortest_edge_resize_and_center_crop() {
    // 382 x 640 landscape -> shortest_edge 224 gives 224 x 375.
    trtmc::mobilenet_v1::PreprocessConfig config;
    const auto landscape = trtmc::mobilenet_v1::detail::resize_output_size(382, 640, config);
    check(landscape.height == 224 && landscape.width == 375,
          "landscape shortest_edge preserves aspect ratio");
    const auto portrait = trtmc::mobilenet_v1::detail::resize_output_size(640, 382, config);
    check(portrait.height == 375 && portrait.width == 224,
          "portrait shortest_edge preserves aspect ratio");

    // A 64 x 256 image with black left quarter and white rest: resizing short
    // edge to 32 yields 32 x 128 (black in columns 0..31); center cropping to
    // 32 x 32 takes columns 48..79, which are all white (1.0).
    constexpr std::int32_t kHeight = 64;
    constexpr std::int32_t kWidth = 256;
    std::vector<float> pixels(static_cast<std::size_t>(kHeight) * kWidth * 3U);
    for (std::int32_t y = 0; y < kHeight; ++y) {
        for (std::int32_t x = 0; x < kWidth; ++x) {
            for (std::int32_t c = 0; c < 3; ++c) {
                pixels[(static_cast<std::size_t>(y) * kWidth + x) * 3U + c] =
                    x < (kWidth / 4) ? 0.0F : 1.0F;
            }
        }
    }
    trtmc::mobilenet_v1::PreprocessConfig crop_cfg;
    crop_cfg.input_image_h = 32;
    crop_cfg.input_image_w = 32;
    crop_cfg.do_resize = true;
    crop_cfg.resize_shortest_edge = 32;
    crop_cfg.do_center_crop = true;
    crop_cfg.crop_height = 32;
    crop_cfg.crop_width = 32;
    crop_cfg.do_rescale = true;
    crop_cfg.do_normalize = false;
    const auto cropped =
        trtmc::mobilenet_v1::preprocess_image(pixels.data(), kHeight, kWidth, crop_cfg);
    check(cropped.size() == 3U * 32U * 32U, "center crop output has expected element count");
    if (cropped.size() == 3U * 32U * 32U) {
        check(cropped[16U * 32U + 0U] == 1.0F && cropped[16U * 32U + 31U] == 1.0F,
              "shortest_edge resize + center crop drops the black left quarter");
    }
}

void test_center_crop_pads_small_images_with_zeros() {
    // 5 x 5 white image with do_resize=false, crop_size=8x8 -> ceil((8-5)/2)=2
    // zero rows/cols at top/left, white at rows/cols 2..6, zero at row/col 7.
    std::vector<float> white(5U * 5U * 3U, 1.0F);
    trtmc::mobilenet_v1::PreprocessConfig cfg;
    cfg.input_image_h = 8;
    cfg.input_image_w = 8;
    cfg.do_resize = false;
    cfg.do_center_crop = true;
    cfg.crop_height = 8;
    cfg.crop_width = 8;
    cfg.do_rescale = true;
    cfg.do_normalize = false;
    const auto out = trtmc::mobilenet_v1::preprocess_image(white.data(), 5, 5, cfg);
    check(out.size() == 3U * 8U * 8U, "padded center crop output has 8x8 size");
    if (out.size() == 3U * 8U * 8U) {
        check(out[1U * 8U + 2U] == 0.0F, "top padding rows are zero");
        check(out[2U * 8U + 1U] == 0.0F, "left padding cols are zero");
        check(out[2U * 8U + 2U] == 1.0F && out[6U * 8U + 6U] == 1.0F,
              "centered source pixels land at [2..6, 2..6]");
        check(out[7U * 8U + 2U] == 0.0F && out[2U * 8U + 7U] == 0.0F,
              "bottom and right padding border is zero");
    }
}

void test_index_arithmetic_beyond_int32() {
    using trtmc::mobilenet_v1::detail::pillow_tap_byte_offset;
    using trtmc::mobilenet_v1::detail::pillow_tap_range;
    using trtmc::mobilenet_v1::detail::pillow_vertical_pass_first;

    check(pillow_tap_byte_offset(999, 1'000'000) == std::size_t{2'997'000'000},
          "a row offset above INT32_MAX is exact");
    check(pillow_tap_byte_offset(1, 800'000'000) == std::size_t{2'400'000'000},
          "a row stride above INT32_MAX is exact");
    check(!pillow_vertical_pass_first(300, 2'000'000'000, 256, 256),
          "the pass order compares losses beyond int32");
    check(pillow_vertical_pass_first(11, 7, 2, 6) && !pillow_vertical_pass_first(7, 11, 4, 6),
          "the pass order matches Pillow 13");
    const auto edge = pillow_tap_range(2'147'483'000.0, 16'777'216.0, 2'147'483'647);
    check(edge.first == 2'130'705'784 && edge.end == 2'147'483'647,
          "a tap range near INT32_MAX is clamped, not wrapped");
}

void test_rescale_and_normalization_follow_reference() {
    trtmc::mobilenet_v1::PreprocessConfig config;
    config.input_image_h = 4;
    config.input_image_w = 4;
    config.do_resize = false;
    config.do_center_crop = true;
    config.crop_height = 4;
    config.crop_width = 4;
    config.do_rescale = true;
    config.rescale_factor = 1.0 / 255.0;
    config.do_normalize = true;
    config.image_mean = {0.5F, 0.45F, 0.4F};
    config.image_std = {0.5F, 0.25F, 0.2F};

    std::vector<float> pixels(3U * 4U * 4U, 200.0F / 255.0F);
    const auto out = trtmc::mobilenet_v1::preprocess_image(pixels.data(), 4, 4, config);
    const auto plane = std::size_t{16};
    check(out.size() == 3U * plane, "normalized output has expected element count");
    if (out.size() == 3U * plane) {
        for (std::size_t c = 0; c < 3U; ++c) {
            const auto rescaled = static_cast<float>(200.0 * (1.0 / 255.0));
            const float expected = (rescaled - config.image_mean[c]) / config.image_std[c];
            check(out[c * plane] == expected, "each channel uses its own mean and std");
        }
    }
}

void test_invalid_inputs_and_extreme_aspect_ratio_refused() {
    auto config = explicit_resize_config(4, 4);
    bool threw = false;
    try {
        trtmc::mobilenet_v1::preprocess_image(nullptr, 4, 4, config);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "a null image is refused");

    std::vector<float> pixels(3U * 4U * 4U, 0.5F);
    for (float value : {-0.1F, 1.1F, std::numeric_limits<float>::infinity(),
                        std::numeric_limits<float>::quiet_NaN()}) {
        pixels.front() = value;
        threw = false;
        try {
            trtmc::mobilenet_v1::preprocess_image(pixels.data(), 4, 4, config);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        check(threw, "out-of-range or nonfinite RGB samples are refused");
    }

    // Extreme aspect ratio (1 x 20000 exceeds kMaxInputEdge; 1 x 10000 with
    // shortest_edge=2 resizes to 2 x 20000 which exceeds kMaxInputEdge even
    // though total pixels are well below kMaxPixels).
    trtmc::mobilenet_v1::PreprocessConfig aspect_cfg;
    aspect_cfg.input_image_h = 2;
    aspect_cfg.input_image_w = 2;
    aspect_cfg.resize_shortest_edge = 2;
    aspect_cfg.crop_height = 2;
    aspect_cfg.crop_width = 2;
    std::vector<float> strip(10'000U * 3U, 0.5F);
    threw = false;
    try {
        trtmc::mobilenet_v1::preprocess_image(strip.data(), 1, 10'000, aspect_cfg);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "resized edge exceeding per-axis plan bound is refused before allocating");
}

} // namespace

int main() {
    test_bilinear_matches_pillow_byte_for_byte();
    test_shortest_edge_resize_and_center_crop();
    test_center_crop_pads_small_images_with_zeros();
    test_index_arithmetic_beyond_int32();
    test_rescale_and_normalization_follow_reference();
    test_invalid_inputs_and_extreme_aspect_ratio_refused();
    if (g_failures != 0) {
        std::cerr << g_failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "mobilenet_v1 image preprocess: all checks passed\n";
    return 0;
}
