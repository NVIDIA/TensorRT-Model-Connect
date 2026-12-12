/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/hunyuan_video1_5/runtime/sampling.h"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using trtmc::hunyuan_video1_5::apply_cfg;
using trtmc::hunyuan_video1_5::flow_match_sigmas;
using trtmc::hunyuan_video1_5::guidance_enabled;

namespace {
void check(double actual, double expected, double tolerance, const char* context) {
    if (!std::isfinite(actual) || std::abs(actual - expected) > tolerance)
        throw std::runtime_error(std::string(context) + ": got " + std::to_string(actual));
}

template <class Fn>
void expect_throw(Fn&& fn, const char* context) {
    bool threw = false;
    try {
        fn();
    } catch (const std::exception&) {
        threw = true;
    }
    if (!threw)
        throw std::runtime_error(std::string("Expected exception: ") + context);
}
} // namespace

int main() {
    const auto sigmas = flow_match_sigmas(5, 5.0F);
    check(sigmas.size(), 6.0, 0.0, "sigma count");
    check(sigmas.front(), 1.0, 0.0, "initial sigma");
    check(sigmas[1], 20.0 / 21.0, 1e-7, "shifted sigma 1");
    check(sigmas[4], 5.0 / 9.0, 1e-7, "last model evaluation sigma");
    check(sigmas.back(), 0.0, 0.0, "terminal sigma");

    if (guidance_enabled(1.0) || guidance_enabled(1.0 + 1e-12) ||
        guidance_enabled(std::numeric_limits<double>::quiet_NaN()))
        throw std::runtime_error("guidance_enabled should be false for 1.0 or NaN");
    if (!guidance_enabled(6.0) || !guidance_enabled(0.0) || !guidance_enabled(1.01))
        throw std::runtime_error("guidance_enabled should be true for 6.0, 0.0, 1.01");

    std::vector<float> cond{2.0F, -1.0F};
    const std::vector<float> uncond{0.5F, 1.0F};
    apply_cfg(6.0, cond, uncond);
    check(cond[0], 0.5 + 6.0 * (2.0 - 0.5), 1e-6, "CFG channel 0");
    check(cond[1], 1.0 + 6.0 * (-1.0 - 1.0), 1e-6, "CFG channel 1");

    // scale == 1.0 is a no-op even when uncond differs.
    std::vector<float> noop{3.0F, 4.0F};
    apply_cfg(1.0, noop, uncond);
    check(noop[0], 3.0, 0.0, "scale 1.0 no-op 0");
    check(noop[1], 4.0, 0.0, "scale 1.0 no-op 1");

    // Rejects invalid inputs, degenerate FP32 shifts, and overflowed combined CFG values.
    expect_throw([] { (void)flow_match_sigmas(0, 5.0F); }, "zero steps");
    expect_throw([] { (void)flow_match_sigmas(5, 0.0F); }, "zero shift");
    expect_throw([] { (void)flow_match_sigmas(50, 1e12F); }, "degenerate shift collapses FP32");
    expect_throw(
        [] {
            std::vector<float> a{1.0F};
            apply_cfg(-1.0, a, {1.0F});
        },
        "negative guidance_scale");
    expect_throw(
        [] {
            std::vector<float> a{std::numeric_limits<float>::max()};
            apply_cfg(6.0, a, {-std::numeric_limits<float>::max()});
        },
        "overflowing CFG prediction");
    return 0;
}
