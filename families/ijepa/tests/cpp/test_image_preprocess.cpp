/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/ijepa/runtime/image_preprocess.h"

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

trtmc::ijepa::PreprocessConfig identity_config(std::int32_t height, std::int32_t width) {
    trtmc::ijepa::PreprocessConfig config;
    config.input_image_h = height;
    config.input_image_w = width;
    config.image_mean = {0.0F, 0.0F, 0.0F};
    config.image_std = {1.0F, 1.0F, 1.0F};
    config.rescale_factor = 1.0 / 255.0;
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
    const auto out = trtmc::ijepa::preprocess_image(source.data(), source_h, source_w,
                                                    identity_config(height, width));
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
    check_against_pillow(7, 11, 4, 6, kPillow4x6, "a shrink matches Pillow bilinear bytes");
    check_against_pillow(7, 11, 9, 5, kPillow9x5,
                         "a mixed grow/shrink matches Pillow bilinear bytes");
    check_against_pillow(11, 7, 2, 6, kPillow2x6VerticalFirst,
                         "a tall shrink runs Pillow 13 vertical pass first");
}

void test_wide_image_is_squashed_not_cropped() {
    constexpr std::int32_t kHeight = 64;
    constexpr std::int32_t kWidth = 256;
    constexpr std::int32_t kBoundary = kWidth / 4;
    std::vector<float> pixels(static_cast<std::size_t>(kHeight) * kWidth * 3U);
    for (std::int32_t y = 0; y < kHeight; ++y) {
        for (std::int32_t x = 0; x < kWidth; ++x) {
            for (std::int32_t c = 0; c < 3; ++c) {
                pixels[(static_cast<std::size_t>(y) * kWidth + x) * 3U + c] =
                    x < kBoundary ? 0.0F : 1.0F;
            }
        }
    }
    const auto out =
        trtmc::ijepa::preprocess_image(pixels.data(), kHeight, kWidth, identity_config(32, 32));
    check(out.size() == 3U * 32U * 32U, "output is planar at the configured size");
    check(out[16U * 32U + 2U] == 0.0F, "black left quarter survives the squash");
    check(out[16U * 32U + 29U] == 1.0F, "right edge survives the squash");
    check(out[16U * 32U + 7U] < 0.5F && out[16U * 32U + 8U] > 0.5F,
          "boundary lands at a quarter of the output width");
}

void test_index_arithmetic_beyond_int32() {
    using trtmc::ijepa::detail::pillow_tap_byte_offset;
    using trtmc::ijepa::detail::pillow_tap_range;
    using trtmc::ijepa::detail::pillow_vertical_pass_first;

    check(pillow_tap_byte_offset(999, 1'000'000) == std::size_t{2'997'000'000},
          "row offset above INT32_MAX is exact");
    check(pillow_tap_byte_offset(1, 800'000'000) == std::size_t{2'400'000'000},
          "row stride above INT32_MAX is exact");
    check(pillow_tap_byte_offset(800'000'000, 1) == std::size_t{2'400'000'000},
          "column offset above INT32_MAX is exact");
    check(!pillow_vertical_pass_first(300, 2'000'000'000, 256, 256),
          "pass order compares losses beyond int32");
    check(pillow_vertical_pass_first(11, 7, 2, 6) && !pillow_vertical_pass_first(7, 11, 4, 6),
          "pass order matches Pillow 13 rule");

    const auto edge = pillow_tap_range(2'147'483'000.0, 16'777'216.0, 2'147'483'647);
    check(edge.first == 2'130'705'784 && edge.end == 2'147'483'647,
          "tap range near INT32_MAX is clamped, not wrapped");
}

void test_rescale_and_normalization() {
    trtmc::ijepa::PreprocessConfig config;
    config.input_image_h = 4;
    config.input_image_w = 4;
    std::vector<float> pixels(3U * 4U * 4U, 200.0F / 255.0F);
    const auto out = trtmc::ijepa::preprocess_image(pixels.data(), 4, 4, config);
    const auto plane = std::size_t{16};
    for (std::size_t c = 0; c < 3U; ++c) {
        const auto rescaled = static_cast<float>(200.0 * (1.0 / 255.0));
        const float expected = (rescaled - config.image_mean[c]) / config.image_std[c];
        check(out[c * plane] == expected, "each channel matches ViTImageProcessor normalization");
    }
}

void test_fp64_mean_pooling_avoids_fp32_cancellation() {
    // 256 rows: row 0 = +1e8, row 255 = -1e8, rows 1..254 = 1.0 -> exact sum = 254.0,
    // exact mean = 254.0 / 256.0 = 0.9921875. At 1e8 float32 ULP is 8.0, so naive
    // float32 accumulation drops every +1.0 term and yields 0.0.
    constexpr std::size_t kRows = 256;
    constexpr std::size_t kCols = 2;
    std::vector<float> rows(kRows * kCols, 1.0F);
    rows[0] = 1.0e8F;
    rows[1] = 1.0e8F;
    rows[(kRows - 1) * kCols + 0] = -1.0e8F;
    rows[(kRows - 1) * kCols + 1] = -1.0e8F;
    // Compare against naive float32 sum (which drops 1.0 onto 1e8 -> 0.0 mean).
    float naive_fp32 = 0.0F;
    for (std::size_t r = 0; r < kRows; ++r)
        naive_fp32 += rows[r * kCols];
    naive_fp32 /= static_cast<float>(kRows);
    check(std::abs(naive_fp32 - (254.0F / 256.0F)) > 0.5F,
          "naive float32 accumulation loses precision on large-offset rows");

    const auto pooled = trtmc::ijepa::detail::mean_pool_rows(rows.data(), kRows, kCols);
    check(pooled.size() == kCols && pooled[0] == 254.0F / 256.0F && pooled[1] == 254.0F / 256.0F,
          "FP64 mean pooling recovers exact mean under large-offset cancellation");
}

void test_invalid_inputs_are_refused() {
    auto config = identity_config(4, 4);
    bool threw = false;
    try {
        trtmc::ijepa::preprocess_image(nullptr, 4, 4, config);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "null image is refused");

    threw = false;
    config.image_std = {0.5F, 0.0F, 0.5F};
    std::vector<float> pixels(3U * 4U * 4U, 0.5F);
    try {
        trtmc::ijepa::preprocess_image(pixels.data(), 4, 4, config);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "zero std is refused");

    config = identity_config(4, 4);
    for (float value : {-0.1F, 1.1F, std::numeric_limits<float>::infinity(),
                        std::numeric_limits<float>::quiet_NaN()}) {
        pixels.front() = value;
        threw = false;
        try {
            trtmc::ijepa::preprocess_image(pixels.data(), 4, 4, config);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        check(threw, "out-of-range or non-finite pixel is refused");
    }

    std::vector<float> bad_rows = {1.0F, std::numeric_limits<float>::quiet_NaN()};
    threw = false;
    try {
        trtmc::ijepa::detail::mean_pool_rows(bad_rows.data(), 1, 2);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    check(threw, "non-finite feature matrix row is refused");
}

} // namespace

int main() {
    test_bilinear_matches_pillow_byte_for_byte();
    test_wide_image_is_squashed_not_cropped();
    test_index_arithmetic_beyond_int32();
    test_rescale_and_normalization();
    test_fp64_mean_pooling_avoids_fp32_cancellation();
    test_invalid_inputs_are_refused();
    if (g_failures != 0) {
        std::cerr << g_failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "ijepa image preprocess: all checks passed\n";
    return 0;
}
