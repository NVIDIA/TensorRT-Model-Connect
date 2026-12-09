/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/pp_ocrv6_tiny_rec/runtime/recognition.h"

#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace {

void check(bool ok, const char* message) {
    if (!ok)
        throw std::runtime_error(message);
}

void check_image() {
    using namespace trtmc::pp_ocrv6_tiny_rec;
    const std::array<std::uint8_t, 6> pixels{255, 128, 0, 0, 0, 255};
    const auto result =
        prepare_image({pixels.data(), pixels.size(), 1, 2, 3, trtmc::internal::ImageFormat::UInt8});
    const std::size_t plane = kHeight * kMinWidth;
    check(result.width == kMinWidth && result.pixels.size() == 3 * plane, "short image shape");
    check(result.pixels[0] == -1 && result.pixels[plane * 2] == 1, "RGB to BGR order");
    check(std::abs(result.pixels[plane] - (256.0F / 255 - 1)) < 1e-7F, "green normalization");
    check(result.pixels[95] == 1 && result.pixels[96] == 0, "zero pad follows resized content");
    check(result.pixels[47] < 0 && result.pixels[48] > 0, "bilinear center crossing");

    check(resized_width(48, 321) == 321, "wide input remains wide");
    check(resized_width(1001, 6700) == 321, "wide input uses floor");
    check(resized_width(100, 103) == 50, "short input uses ceil");
    check(resized_width(1, std::numeric_limits<std::uint32_t>::max()) == kMaxWidth,
          "oversized ratio is capped without overflow");
}

void check_bilinear_tie() {
    using namespace trtmc::pp_ocrv6_tiny_rec;
    constexpr int height = 40;
    constexpr int width = 100;
    std::vector<std::uint8_t> rgb(height * width * 3);
    rgb[(36 * width + 95) * 3 + 2] = 19;
    rgb[(36 * width + 96) * 3 + 2] = 2;
    rgb[(37 * width + 95) * 3 + 2] = 19;
    rgb[(37 * width + 96) * 3 + 2] = 30;
    const auto result = prepare_image(
        {rgb.data(), rgb.size(), height, width, 3, trtmc::internal::ImageFormat::UInt8});
    // This output has exact bilinear intensity 18.5, which rounds to 18.
    const float expected = static_cast<float>(2 * 18 - 255) / 255.0F;
    check(result.pixels[44 * kMinWidth + 115] == expected,
          "bilinear half-byte tie must round even");
}

void check_float_rgb() {
    using namespace trtmc::pp_ocrv6_tiny_rec;
    std::array<float, 3> rgb{1, 0.5F, 0};
    const std::array<std::uint8_t, 3> bytes{255, 128, 0};
    const trtmc::internal::ImageView view{
        rgb.data(), sizeof(rgb), 1, 1, 3, trtmc::internal::ImageFormat::Float32};
    const auto actual = prepare_image(view);
    const auto expected =
        prepare_image({bytes.data(), bytes.size(), 1, 1, 3, trtmc::internal::ImageFormat::UInt8});
    check(actual.pixels == expected.pixels, "FP32 RGB byte rounding matches uint8");
    for (float invalid : {std::numeric_limits<float>::quiet_NaN(),
                          std::numeric_limits<float>::infinity(), 1.0001F, -0.0001F}) {
        rgb[0] = invalid;
        bool rejected = false;
        try {
            (void)prepare_image(view);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        check(rejected, "invalid float RGB pixel was accepted");
    }
}

void check_downsampled_float_rgb() {
    using namespace trtmc::pp_ocrv6_tiny_rec;
    constexpr std::uint32_t side = 512;
    std::vector<float> rgb(side * side * 3, 0.5F);
    const trtmc::internal::ImageView view{rgb.data(), rgb.size() * sizeof(float),
                                          side,       side,
                                          3,          trtmc::internal::ImageFormat::Float32};
    const std::vector<std::uint8_t> bytes(rgb.size(), 128);
    const auto expected = prepare_image(
        {bytes.data(), bytes.size(), side, side, 3, trtmc::internal::ImageFormat::UInt8});
    check(prepare_image(view).pixels == expected.pixels, "downsampled FP32 RGB parity");

    // The top-left pixel is outside the bilinear footprint when reducing 512 to 48.
    rgb.front() = std::numeric_limits<float>::quiet_NaN();
    try {
        (void)prepare_image(view);
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("unsampled invalid FP32 pixel was accepted");
}

void check_alphabet() {
    using namespace trtmc::pp_ocrv6_tiny_rec;
    std::vector<std::string> valid(kVocabulary, "é");
    valid[0] = "blank";
    auto serialized = nlohmann::json(valid).dump();
    check(parse_characters(serialized) == valid, "CTC vocabulary round trip");
    serialized.append(1, '\0');
    serialized += "garbage";
    try {
        (void)parse_characters(serialized);
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("CTC vocabulary accepted a raw NUL and trailing bytes");
}

void check_ctc() {
    using namespace trtmc::pp_ocrv6_tiny_rec;
    const std::vector<std::string> alphabet{"blank", "A", "é"};
    // Two adjacent A frames collapse and a blank separates the next A. A tied
    // frame picks the lowest label. Scores exceed the FP16 range.
    const std::vector<float> logits{
        0, 0, 100000, 0, 100000, 0,      0,  0,      0, // blank channel
        9, 7, 0,      8, 100001, 0,      0,  200000, 0, // A
        0, 0, 0,      0, 100000, 100001, 10, 200000, 0, // é
    };
    const auto result = decode_ctc(logits.data(), 9, alphabet);
    check(result.text == "AAéA", "CTC collapse, blanks, ties, FP32 scores and UTF-8");
    check(result.token_ids == std::vector<std::int32_t>{1, 1, 2, 1}, "CTC ids");

    auto invalid = logits;
    invalid[0] = std::numeric_limits<float>::quiet_NaN();
    try {
        (void)decode_ctc(invalid.data(), 9, alphabet);
    } catch (const std::runtime_error&) {
        return;
    }
    throw std::runtime_error("CTC decoder accepted NaN");
}

} // namespace

int main() {
    try {
        check_image();
        check_bilinear_tie();
        check_float_rgb();
        check_downsampled_float_rgb();
        check_alphabet();
        check_ctc();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
