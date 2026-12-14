/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/kandinsky22/runtime/sampling.h"

#include <cmath>
#include <iostream>

int main() {
    using namespace trtmc::kandinsky22;
    // Independent official DDPMScheduler: first of three steps, timestep 667,
    // using the checkpoint beta schedule and fixed-small variance.
    const float samples[]{-2., -.25, .5, 2.}, prediction[]{.2, -.4, .7, -.1},
        noise[]{.3, -1., .25, .8};
    const float expected[]{-.7922437787F, -.4156671166F, -.2058773786F, 1.6111013889F};
    for (size_t i = 0; i < 4; ++i) {
        const float value = ddpm_step(samples[i], prediction[i], noise[i], .2162299007F,
                                      .9763424397F, .5880372524F, .2137656957F, .7444160581F);
        if (!std::isfinite(value) || std::abs(value - expected[i]) > 3e-7F) {
            std::cerr << "DDPM golden mismatch\n";
            return 1;
        }
    }
    NoiseStream first(7), second(7), other(13);
    auto prefix = first.normal(17), suffix = first.normal(23), whole = second.normal(40);
    prefix.insert(prefix.end(), suffix.begin(), suffix.end());
    if (prefix != whole || prefix == other.normal(40)) {
        std::cerr << "Noise stream continuity mismatch\n";
        return 1;
    }
    return 0;
}
