/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/depth_pro/runtime/geometry.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <new>
#include <stdexcept>

namespace {

std::size_t largest_allocation = 0;

} // namespace

// This test executable measures allocations made by the geometry call.
void* operator new(std::size_t size) {
    largest_allocation = std::max(largest_allocation, size);
    if (void* p = std::malloc(size == 0 ? 1 : size))
        return p;
    throw std::bad_alloc();
}

void operator delete(void* p) noexcept {
    std::free(p);
}
void operator delete(void* p, std::size_t) noexcept {
    std::free(p);
}

namespace {

void near(float actual, float expected, float tolerance) {
    if (!std::isfinite(actual) || std::abs(actual - expected) > tolerance) {
        std::cerr << "Expected " << expected << ", got " << actual << '\n';
        throw std::runtime_error("DepthPro numerical mismatch");
    }
}

} // namespace

int main() {
    using namespace trtmc;
    const std::array<std::uint8_t, 6> image{0, 64, 255, 255, 128, 0};
    const internal::ImageView view{
        image.data(), image.size(), 1, 2, 3, internal::ImageFormat::UInt8};
    const auto pixels = depth_pro::prepare_image(view, 1);
    near(pixels.at(0), 0.0F, 1e-7F);
    near(pixels.at(1), 192.0F / 255.0F - 1.0F, 1e-7F);
    near(pixels.at(2), 0.0F, 1e-7F);

    const std::array<float, 4> inverse{1, 3, 1, 3};
    const auto resized = depth_pro::metric_geometry(inverse.data(), 2, 90.0F, 1, 1);
    // Resize inverse depth, then invert. The mean of individual depths is 1/3.
    near(resized.depth.at(0), 0.25F, 1e-7F);
    const auto geometry = depth_pro::metric_geometry(inverse.data(), 2, 90.0F, 1, 2);
    near(geometry.normalized_intrinsics[0], 0.5F, 1e-7F);
    near(geometry.normalized_intrinsics[4], 1.0F, 1e-7F);
    near(geometry.points.at(0), -0.5F, 1e-7F);
    near(geometry.points.at(1), -0.25F, 1e-7F);
    near(geometry.points.at(2), 0.5F, 1e-7F);
    near(geometry.points.at(3), 0.0F, 1e-7F);

    largest_allocation = 0;
    const auto panorama = depth_pro::metric_geometry(inverse.data(), 2, 90.0F, 1, 4096);
    if (largest_allocation > panorama.points.size() * sizeof(float))
        throw std::runtime_error("Panorama allocated a destination-axis sampling table");
    near(panorama.depth.front(), 0.5F, 1e-7F);
    near(panorama.depth.back(), 1.0F / 6.0F, 1e-7F);
    const std::array<float, 4> vertical{1, 1, 3, 3};
    largest_allocation = 0;
    const auto strip = depth_pro::metric_geometry(vertical.data(), 2, 90.0F, 4096, 1);
    if (largest_allocation > strip.points.size() * sizeof(float))
        throw std::runtime_error("Vertical strip allocated a destination-axis sampling table");
    near(strip.depth.front(), 0.5F, 1e-7F);
    near(strip.depth.back(), 1.0F / 6.0F, 1e-7F);

    // A low-precision (FP16) inverse depth would round these samples to zero
    // before the FOV scale can bring them above the lower depth clamp.
    const float dim = 2.5e-8F;
    const auto distant = depth_pro::metric_geometry(&dim, 1, 179.99F, 1, 1);
    near(distant.depth.at(0), 1744.0F, 3.0F);

    // Multiplying in FP32 first would overflow to infinity even though the
    // calibrated, clamped result is finite. The interpolation must stay wide.
    const std::array<float, 4> extreme{0, std::numeric_limits<float>::max(), 0, 0};
    const auto bounded = depth_pro::metric_geometry(extreme.data(), 2, 120.0F, 2, 2);
    near(bounded.depth.at(0), 10000.0F, 1e-3F);
    near(bounded.depth.at(1), 0.0001F, 1e-8F);

    // A 5-to-1 resize samples the center, so the first NaN is outside its taps.
    std::array<float, 15> nonfinite{};
    nonfinite[0] = std::numeric_limits<float>::quiet_NaN();
    const internal::ImageView float_view{
        nonfinite.data(), sizeof(nonfinite), 1, 5, 3, internal::ImageFormat::Float32};
    bool refused_nan = false;
    try {
        (void)depth_pro::prepare_image(float_view, 1);
    } catch (const std::invalid_argument&) {
        refused_nan = true;
    }
    if (!refused_nan)
        throw std::runtime_error("Downsampled image accepted a non-finite pixel");

    try {
        (void)depth_pro::metric_geometry(inverse.data(), 2, 180.0F, 1, 1);
    } catch (const std::runtime_error&) {
        return 0;
    }
    throw std::runtime_error("Invalid predicted FOV was accepted");
}
