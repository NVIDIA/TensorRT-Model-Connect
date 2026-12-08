/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/deit/runtime/image_preprocess.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <new>
#include <stdexcept>
#include <vector>

namespace {
std::size_t allocation_limit = std::numeric_limits<std::size_t>::max();
}

// Keep calls at the replacement allocation boundary to avoid GCC's false
// mismatched-allocation warning after inlining the malloc/free implementation.
[[gnu::noinline]] void* operator new(std::size_t bytes) {
    if (bytes <= allocation_limit) {
        if (auto* pointer = std::malloc(std::max(bytes, std::size_t{1})))
            return pointer;
    }
    throw std::bad_alloc();
}

[[gnu::noinline]] void operator delete(void* pointer) noexcept {
    std::free(pointer);
}

[[gnu::noinline]] void operator delete(void* pointer, std::size_t) noexcept {
    ::operator delete(pointer);
}

namespace {

constexpr trtmc::DeitPreprocessConfig kConfig{
    3, 6, {0.485F, 0.456F, 0.406F}, {0.229F, 0.224F, 0.225F}};

void check(std::int32_t width, std::int32_t height, const std::array<std::uint8_t, 27>& resized) {
    std::vector<float> source;
    for (std::int32_t y = 0; y < height; ++y) {
        for (std::int32_t x = 0; x < width; ++x) {
            for (std::int32_t c = 0; c < 3; ++c)
                source.push_back(static_cast<float>((x * 37 + y * 53 + c * 71) % 256) / 255.0F);
        }
    }
    const auto output = trtmc::preprocess_deit_image(source.data(), height, width, kConfig);
    if (output.size() != resized.size())
        throw std::runtime_error("DeiT crop has the wrong number of pixels");
    for (std::size_t pixel = 0; pixel < 9; ++pixel) {
        for (std::size_t c = 0; c < 3; ++c) {
            const auto expected =
                (static_cast<float>(resized[pixel * 3 + c]) / 255.0F - kConfig.image_mean[c]) /
                kConfig.image_std[c];
            if (!(std::abs(output[c * 9 + pixel] - expected) <= 1e-6F))
                throw std::runtime_error("DeiT crop differs from Pillow bicubic RGB");
        }
    }
}

void rejects_nonfinite_pixels() {
    // The first source row is outside the retained crop's vertical support.
    std::vector<float> pixels(30 * 3, 0.0F);
    pixels[1] = std::numeric_limits<float>::quiet_NaN();
    auto config = kConfig;
    config.resize_size = 12;
    try {
        trtmc::preprocess_deit_image(pixels.data(), 30, 1, config);
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("DeiT accepted a nonfinite source pixel");
}

void rejects_normalization_overflow() {
    auto config = kConfig;
    config.image_std[0] = std::numeric_limits<float>::denorm_min();
    const std::array<float, 3> rgb{1.0F, 1.0F, 1.0F};
    try {
        trtmc::preprocess_deit_image(rgb.data(), 1, 1, config);
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("DeiT accepted a normalization that overflows float32");
}

void resizes_tall_rgb_under_a_single_allocation_limit() {
    constexpr std::int32_t height = 4096;
    auto config = kConfig;
    config.image_size = 128;
    config.resize_size = 146;
    const std::vector<float> source(height * 3, 0.5F);

    // A complete horizontal intermediate needs height * 128 * 3 bytes.
    allocation_limit = 512 * 1024;
    const auto output = trtmc::preprocess_deit_image(source.data(), height, 1, config);
    allocation_limit = std::numeric_limits<std::size_t>::max();

    const std::size_t plane = static_cast<std::size_t>(config.image_size) * config.image_size;
    if (output.size() != 3 * plane)
        throw std::runtime_error("DeiT tall resize returned the wrong shape");
    for (std::size_t channel = 0; channel < 3; ++channel) {
        const auto expected =
            (128.0F / 255.0F - config.image_mean[channel]) / config.image_std[channel];
        for (std::size_t pixel = 0; pixel < plane; ++pixel) {
            if (!(std::abs(output[channel * plane + pixel] - expected) <= 1e-6F))
                throw std::runtime_error("DeiT tall resize changed a constant image");
        }
    }
}

} // namespace

int main() {
    // Pillow 12 RGB resize to 6x6 followed by crop((1, 1, 4, 4)).
    check(7, 5, {84, 154, 187, 127, 219, 61,  170, 137, 80,  129, 228, 83, 181, 197,
                 39, 246, 55,  97,  183, 149, 42,  183, 113, 104, 162, 58, 146});
    check(13, 3, {110, 182, 170, 187, 69,  76,  62, 79,  167, 144, 185, 80,  182, 52,
                  104, 52,  113, 194, 177, 167, 46, 160, 57,  138, 64,  149, 199});
    check(3, 13, {160, 156, 119, 183, 109, 87,  189, 98,  79,  91, 81,  152, 114, 101,
                  180, 114, 122, 186, 125, 185, 73,  139, 164, 96, 160, 129, 99});
    rejects_nonfinite_pixels();
    rejects_normalization_overflow();
    resizes_tall_rgb_under_a_single_allocation_limit();
}
