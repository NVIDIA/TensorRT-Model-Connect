/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/hunyuan_image/runtime/sampling.h"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using trtmc::hunyuan_image::flow_match_sigmas;
using trtmc::hunyuan_image::Guidance;
using trtmc::hunyuan_image::GuidanceConfig;

namespace {
void check(double actual, double expected, double tolerance, const char* context) {
    if (!std::isfinite(actual) || std::abs(actual - expected) > tolerance)
        throw std::runtime_error(std::string(context) + ": got " + std::to_string(actual));
}
} // namespace

int main() {
    const auto sigmas = flow_match_sigmas(5, 5.0F);
    check(sigmas.front(), 1.0, 0, "initial sigma");
    check(sigmas[1], 20.0 / 21.0, 1e-7, "shifted sigma");
    check(sigmas[4], 5.0 / 9.0, 1e-7, "last model evaluation");
    check(sigmas.back(), 0.0, 0, "terminal sigma");

    // Configured transition step is inclusive for CFG. Its momentum seeds the APG step.
    Guidance guidance(GuidanceConfig{3.5F, 10.0F, -0.5F, 10.0F, 0.0F, 5});
    const std::vector<float> cond{2.0F, 0.0F};
    const std::vector<float> uncond{0.0F, -2.0F};
    std::vector<float> predicted = cond;
    guidance.apply(5, predicted, uncond);
    check(predicted[0], 7.0, 0, "last CFG step");
    check(predicted[1], 5.0, 0, "last CFG step");
    predicted = cond;
    guidance.apply(6, predicted, uncond);
    check(predicted[0], 0.0, 0, "parallel part removed");
    check(predicted[1], 8.0, 0, "momentum reused");

    // A BF16/FP32 square of each residual overflows. The projected update is finite.
    Guidance wide(GuidanceConfig{3.5F, 10.0F, 0.0F, 10.0F, 0.0F, 0});
    predicted = {1e25F, 1e25F};
    wide.apply(1, predicted, std::vector<float>{1e25F, 0.0F});
    check(predicted[1], 50.0, 1e-5, "wide projection keeps the clipped orthogonal update");

    // The two predictions are finite but their difference cannot fit in FP32.
    Guidance extreme(GuidanceConfig{3.5F, 10.0F, 0.0F, 10.0F, 0.0F, 0});
    const float max = std::numeric_limits<float>::max();
    predicted = {0.0F, max};
    extreme.apply(1, predicted, std::vector<float>{0.0F, -max});
    check(predicted[0], 0.0, 0, "wide momentum stays finite");
    check(predicted[1], -max, 0, "parallel part removed from wide momentum");
}
