/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/moss_image/runtime/sampling.h"

#include <cmath>
#include <stdexcept>
#include <vector>

namespace {

bool close_to(float actual, float expected, float tol) {
    return std::isfinite(actual) && std::fabs(actual - expected) <= tol;
}

} // namespace

int main() {
    using namespace trtmc::moss_image;

    const auto one = sigma_schedule(1);
    if (one.size() != 2 || !close_to(one[0], 1.0F, 1e-6F) || one[1] != 0.0F)
        throw std::runtime_error("1-step MOSS-Image sigma schedule mismatch");

    const auto fifty = sigma_schedule(50);
    const std::vector<float> expected_50 = {
        1.000F, 0.996F, 0.992F, 0.987F, 0.983F, 0.978F, 0.973F, 0.968F, 0.963F, 0.957F, 0.952F,
        0.946F, 0.939F, 0.933F, 0.926F, 0.919F, 0.912F, 0.905F, 0.897F, 0.888F, 0.880F, 0.871F,
        0.861F, 0.851F, 0.840F, 0.829F, 0.817F, 0.805F, 0.791F, 0.777F, 0.762F, 0.746F, 0.729F,
        0.711F, 0.692F, 0.671F, 0.648F, 0.623F, 0.597F, 0.568F, 0.536F, 0.501F, 0.463F, 0.421F,
        0.373F, 0.321F, 0.261F, 0.193F, 0.115F, 0.024F, 0.000F};
    if (fifty.size() != expected_50.size())
        throw std::runtime_error("50-step MOSS-Image sigma schedule length mismatch");
    for (std::size_t i = 0; i < expected_50.size(); ++i) {
        if (!close_to(fifty[i], expected_50[i], 1e-6F))
            throw std::runtime_error("50-step MOSS-Image snapped sigma mismatch");
    }

    const auto thousand = sigma_schedule(1000);
    if (thousand.size() != 616 || thousand.front() != 1.0F || thousand.back() != 0.0F)
        throw std::runtime_error("1000-step MOSS-Image deduplicated schedule size mismatch");
    const std::vector<float> expected_1000_head = {1.000F, 0.999F, 0.998F, 0.997F,
                                                   0.996F, 0.995F, 0.994F, 0.993F};
    for (std::size_t i = 0; i < expected_1000_head.size(); ++i) {
        if (!close_to(thousand[i], expected_1000_head[i], 1e-6F))
            throw std::runtime_error("1000-step MOSS-Image schedule head mismatch");
    }
    const std::vector<float> expected_1000_tail = {0.043F, 0.039F, 0.034F, 0.029F, 0.024F, 0.000F};
    for (std::size_t i = 0; i < expected_1000_tail.size(); ++i) {
        const std::size_t pos = thousand.size() - expected_1000_tail.size() + i;
        if (!close_to(thousand[pos], expected_1000_tail[i], 1e-6F))
            throw std::runtime_error("1000-step MOSS-Image schedule tail mismatch");
    }
    for (std::size_t i = 1; i < thousand.size(); ++i) {
        if (!(thousand[i] < thousand[i - 1]))
            throw std::runtime_error("1000-step MOSS-Image sigmas must strictly decrease");
    }

    const auto sinu = time_sinusoid(1000.0F);
    if (sinu.size() != 256)
        throw std::runtime_error("time_sinusoid must produce 256 floats");
    if (!close_to(sinu[0], static_cast<float>(std::cos(1000.0)), 1e-6F) ||
        !close_to(sinu[128], static_cast<float>(std::sin(1000.0)), 1e-6F))
        throw std::runtime_error("time_sinusoid frequency 0 mismatch");

    const auto rope = build_dit_rope(2, 2, 3);
    if (rope.size() != (4 + 3) * 128)
        throw std::runtime_error("build_dit_rope size mismatch");
    // Text token 0 has coords (0, 0, 0, 0) -> sin=0, cos=1 everywhere.
    const std::size_t text0 = 4 * 128;
    for (std::size_t i = 0; i < 64; ++i) {
        if (rope[text0 + i] != 0.0F || rope[text0 + 64 + i] != 1.0F)
            throw std::runtime_error("build_dit_rope text token 0 must be identity");
    }

    std::vector<float> cos_half, sin_half;
    build_text_rope(0, 4, cos_half, sin_half);
    if (cos_half.size() != 4 * 32 || sin_half.size() != 4 * 32)
        throw std::runtime_error("build_text_rope size mismatch");
    for (std::size_t j = 0; j < 32; ++j) {
        if (cos_half[j] != 1.0F || sin_half[j] != 0.0F)
            throw std::runtime_error("build_text_rope pos 0 must be identity");
    }

    if (!close_to(guided_velocity(2.0F, 1.0F, 3.0F), 4.0F, 1e-6F))
        throw std::runtime_error("CFG formula mismatch");
    if (!close_to(next_latent(1.0F, 2.0F, 0.8F, 0.6F), 0.6F, 1e-6F))
        throw std::runtime_error("Euler update mismatch");
}
