/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/aura_flow/runtime/sampling.h"

#include <stdexcept>
#include <vector>

int main() {
    using namespace trtmc::aura_flow;
    // FlowMatchEulerDiscreteScheduler with shift=1.73 and five inference steps.
    const std::vector<float> expected{0x1p0F,         0x1.ad721ep-1F, 0x1.44dd6cp-1F,
                                      0x1.782b7ap-2F, 0x1.878152p-9F, 0.0F};
    if (flow_match_sigmas(5, 1.73) != expected ||
        flow_match_sigmas(1, 1.73) != std::vector{1.0F, 0.0F})
        throw std::runtime_error("AuraFlow Euler sigma schedule differs from Diffusers");
    std::vector noise{2.0F, 4.0F};
    guide(noise, {1.0F, 8.0F}, 3.5F);
    if (noise != std::vector{4.5F, -6.0F})
        throw std::runtime_error("classifier-free guidance produced a wrong velocity");
    std::vector latent{1.0F, 2.0F};
    euler_step(latent, noise, -0.25F);
    if (latent != std::vector{-0.125F, 3.5F})
        throw std::runtime_error("flow-matching Euler step produced a wrong sample");
    return 0;
}
