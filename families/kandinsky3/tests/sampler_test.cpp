/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/kandinsky3/runtime/sampler.h"

#include <cmath>
#include <stdexcept>
#include <vector>

using namespace trtmc::kandinsky3;

namespace {
void expect_near(float actual, float expected) {
    if (!std::isfinite(actual) || std::abs(actual - expected) > 1.0e-6F)
        throw std::runtime_error("unexpected sampler result");
}
} // namespace

int main() {
    const auto schedule = timesteps(25);
    if (schedule.size() != 25 || schedule.front() != 961 || schedule[1] != 921 ||
        schedule.back() != 1)
        throw std::runtime_error("invalid leading timestep schedule");

    // Non-adjacent inference steps use the next scheduled alpha.
    DdpmStep posterior(0.32F, 0.64F);
    expect_near(posterior.update(0.5F, -0.25F, 0.0F), 0.77541062F);
    expect_near(posterior.update(0.5F, -0.25F, 1.0F), 1.28990637F);

    // The clipped x0 is the only significant contribution in the final step.
    DdpmStep final(0.32F, 1.0F);
    expect_near(final.update(0.75F, -0.25F, 0.0F), 1.0F);
    expect_near(final.update(-0.75F, 0.25F, 0.0F), -1.0F);

    // Large opposing half-precision values are combined in FP32.
    expect_near(guided_epsilon(40000.0F, -40000.0F, 3.0F), 280000.0F);
    return 0;
}
