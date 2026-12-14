/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/poolformer/runtime/image_preprocess.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

void require(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

template <typename Fn>
void require_throws(Fn&& fn, const char* message) {
    bool threw = false;
    try {
        fn();
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    require(threw, message);
}

void check_portrait_resize() {
    using namespace trtmc::poolformer;
    constexpr int width = 11;
    constexpr int height = 40;
    std::vector<std::uint8_t> input(width * height * 3);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const auto value = static_cast<std::uint8_t>((y * 71 + x * 137 + y * x * 13) % 256);
            const auto offset = (y * width + x) * 3;
            input[offset] = input[offset + 1] = input[offset + 2] = value;
        }
    }
    // Pillow 13 RGB bicubic resize to 6x21 followed by the center crop.
    constexpr std::array<int, 16> expected{107, 127, 140, 137, 152, 143, 101, 125,
                                           118, 132, 143, 147, 81,  124, 101, 112};
    const PreprocessConfig config{4, 6, {0.0F, 0.0F, 0.0F}, {1.0F, 1.0F, 1.0F}};
    const auto output = preprocess_image_u8(input.data(), height, width, config);
    for (std::size_t i = 0; i < expected.size(); ++i) {
        require(std::lround(output[i] * 255.0F) == expected[i], "portrait bicubic pixel mismatch");
    }
}

void check_float_quantization() {
    using namespace trtmc::poolformer;
    constexpr int size = 16;
    const PreprocessConfig config{size, size, {0.0F, 0.0F, 0.0F}, {1.0F, 1.0F, 1.0F}};
    const std::vector<float> half(size * size * 3, 0.5F);
    const std::vector<std::uint8_t> byte127(size * size * 3, 127);
    require(preprocess_image_f32(half.data(), size, size, config) ==
                preprocess_image_u8(byte127.data(), size, size, config),
            "float32 half-intensity must truncate to byte 127");

    std::vector<float> floats(size * size * 3);
    std::vector<std::uint8_t> bytes(size * size * 3);
    for (std::size_t i = 0; i < bytes.size(); ++i) {
        bytes[i] = static_cast<std::uint8_t>(i / 3);
        floats[i] = static_cast<float>(bytes[i]) / 255.0F;
    }
    require(preprocess_image_f32(floats.data(), size, size, config) ==
                preprocess_image_u8(bytes.data(), size, size, config),
            "float32 conversion changed a byte-grid value");
}

} // namespace

int main() {
    using namespace trtmc::poolformer;

    check_portrait_resize();
    check_float_quantization();

    // Aspect-preserving shortest-edge resize math matches PoolFormerImageProcessor.
    const auto sq = resized_dimensions(224, 224, 248);
    require(sq.first == 248 && sq.second == 248, "square resize mismatch");
    const auto wide = resized_dimensions(480, 640, 248);
    require(wide.first == 248 && wide.second == 330, "landscape resize mismatch");
    const auto tall = resized_dimensions(640, 480, 248);
    require(tall.first == 330 && tall.second == 248, "portrait resize mismatch");

    // Constant-color rectangular image maps to exact normalized channel values.
    PreprocessConfig cfg;
    cfg.image_size = 16;
    cfg.resize_shortest_edge = 18;
    cfg.image_mean = {0.485F, 0.456F, 0.406F};
    cfg.image_std = {0.229F, 0.224F, 0.225F};

    const std::int32_t h = 24;
    const std::int32_t w = 36;
    std::vector<std::uint8_t> u8_img(static_cast<std::size_t>(h * w * 3));
    std::vector<float> f32_img(static_cast<std::size_t>(h * w * 3));
    const std::uint8_t rgb[3] = {51, 128, 204};
    for (std::size_t i = 0; i < static_cast<std::size_t>(h * w); ++i) {
        for (std::size_t c = 0; c < 3; ++c) {
            u8_img[i * 3 + c] = rgb[c];
            f32_img[i * 3 + c] = static_cast<float>(rgb[c]) / 255.0F;
        }
    }
    const auto out_u8 = preprocess_image_u8(u8_img.data(), h, w, cfg);
    const auto out_f32 = preprocess_image_f32(f32_img.data(), h, w, cfg);
    require(out_u8.size() == 3U * 16U * 16U, "unexpected u8 output size");
    require(out_u8 == out_f32, "u8 and f32 paths disagree on exact byte inputs");
    for (std::size_t c = 0; c < 3; ++c) {
        const float expected =
            (static_cast<float>(static_cast<double>(rgb[c]) / 255.0) - cfg.image_mean[c]) /
            cfg.image_std[c];
        for (std::size_t p = 0; p < 16U * 16U; ++p) {
            require(std::abs(out_u8[c * 256U + p] - expected) <= 1e-6F,
                    "normalized constant pixel mismatch");
        }
    }

    // Center crop retains only the middle region of a landscape image.
    std::vector<std::uint8_t> striped(static_cast<std::size_t>(h * w * 3), 0);
    for (std::int32_t y = 0; y < h; ++y) {
        for (std::int32_t x = 9; x < 27; ++x) {
            striped[static_cast<std::size_t>((y * w + x) * 3)] = 255;
        }
    }
    PreprocessConfig unit_cfg{16, 18, {0.0F, 0.0F, 0.0F}, {1.0F, 1.0F, 1.0F}};
    const auto cropped = preprocess_image_u8(striped.data(), h, w, unit_cfg);
    require(cropped[8 * 16 + 8] > 0.99F, "center pixel should reflect center stripe");

    // Validation rejects invalid dimensions, non-finite pixels, and bad stats.
    require_throws([&] { (void)resized_dimensions(0, 10, 18); }, "zero height accepted");
    f32_img[0] = std::numeric_limits<float>::quiet_NaN();
    require_throws([&] { (void)preprocess_image_f32(f32_img.data(), h, w, cfg); }, "NaN accepted");
    PreprocessConfig bad_cfg = cfg;
    bad_cfg.resize_shortest_edge = 12;
    require_throws([&] { validate_preprocess_config(bad_cfg); }, "resize < crop accepted");
    bad_cfg = cfg;
    bad_cfg.image_std[1] = 0.0F;
    require_throws([&] { validate_preprocess_config(bad_cfg); }, "zero std accepted");

    std::cout << "poolformer image preprocess checks passed\n";
    return 0;
}
