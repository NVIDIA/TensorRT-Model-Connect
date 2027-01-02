/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/joy_echo/runtime/sampling.h"

#include <stdexcept>
int main() {
    using namespace trtmc::joy_echo;
    // With zero velocity, the DMD predictor is the input, followed by fresh noise.
    std::vector<float> sample{1.F, -2.F}, velocity{0.F, 0.F}, noise{3.F, 4.F};
    step(sample, velocity, 1.F, .5F, noise);
    if (sample != std::vector<float>{2.F, 1.F})
        throw std::runtime_error("DMD refresh failed");
    velocity = {2.F, -4.F};
    step(sample, velocity, .5F, 0.F, {});
    if (sample != std::vector<float>{1.F, 3.F})
        throw std::runtime_error("DMD final x0 failed");
    NoiseStream uninterrupted(13), chunked(13);
    auto all = uninterrupted.normal(11), first = chunked.normal(7), last = chunked.normal(4);
    first.insert(first.end(), last.begin(), last.end());
    if (all != first)
        throw std::runtime_error("Noise stream reset between modalities");
    bool rejected = false;
    try {
        step(sample, {1.F}, 1.F, 0.F, {});
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    if (!rejected)
        throw std::runtime_error("Malformed DMD input accepted");
    return 0;
}
