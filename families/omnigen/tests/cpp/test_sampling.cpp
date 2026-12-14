/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/omnigen/runtime/sampling.h"

#include <cmath>
#include <stdexcept>

using namespace trtmc::omnigen;

void require(bool condition) {
    if (!condition)
        throw std::runtime_error("OmniGen sampling regression");
}

int main() {
    const auto sigmas = schedule(4);
    require(sigmas == std::vector<float>({0.0F, 0.25F, 0.5F, 0.75F, 1.0F}));
    require(guided_velocity(8.0F, 2.0F, 4.0F, 2.5F, 1.5F) == 15.0F);
    // The conditional branch subtraction overflows even in FP32. With
    // equal CFG scales the two deltas cancel and leave the unconditional value.
    const float hi = round_bf16(3.0e38F);
    require(guided_velocity(hi, hi, -hi, 2.0F, 2.0F) == hi);
    require(euler_step(1.0F, 1.0F, 0.0F, 0.25F) == 1.25F);
    require(euler_step(1.0F, -3.0F, 0.0F, 0.2F) == 0.3984375F);
    const auto noise = gaussian_noise(3, 43);
    require(noise.size() == 3 && std::isfinite(noise[0]) && noise[0] != noise[1]);
    require(noise == gaussian_noise(3, 43));
    require(noise != gaussian_noise(3, 44));
}
