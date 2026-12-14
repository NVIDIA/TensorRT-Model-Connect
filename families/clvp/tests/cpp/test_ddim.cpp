/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/clvp/runtime/ddim.h"

#include <cmath>
#include <iostream>

int main() {
    struct Fixture {
        std::size_t index;
        double alpha, previous_alpha;
        float expected;
    };
    // Outputs from TorToiSe SpacedDiffusion with its default guidance ramp.
    // Constant guidance gives 0.004126981 at the first step.
    const Fixture fixtures[] = {
        {0, 4.2466522758022494e-05, 8.023918070892644e-05, 0.0070300587F},
        {16, 0.0924990117147658, 0.12534199787743364, 0.0057251323F},
        {31, 0.999975, 1.0, 0.0059450744F},
    };
    for (const auto& fixture : fixtures) {
        const trtmc::clvp::DdimUpdate update(fixture.alpha, fixture.previous_alpha, fixture.index,
                                             32);
        const auto actual = update(0.006F, 0.003F, -0.001F);
        if (std::abs(actual - fixture.expected) > 2e-7F) {
            std::cerr << "DDIM step " << fixture.index << " expected " << fixture.expected
                      << ", received " << actual << '\n';
            return 1;
        }
    }
    return 0;
}
