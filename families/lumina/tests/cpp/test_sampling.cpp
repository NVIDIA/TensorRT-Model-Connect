/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/lumina/runtime/sampling.h"

#include <cmath>
#include <limits>
#include <stdexcept>

int main() {
    using namespace trtmc::lumina;
    const auto one = sigma_schedule(1);
    const auto three = sigma_schedule(3);
    if (one.size() != 2 || one[0] != 1.0F || one[1] != 0.0F || three.size() != 4 ||
        three[0] != 1.0F || three[1] != 0.5005F || three[2] != 0.001F || three[3] != 0.0F)
        throw std::runtime_error("FlowMatch Euler sigmas differ from Diffusers");
    // NumPy linspace(1000, 1, n) / 1000, stored as float32.
    if (sigma_schedule(18)[9] != 0.47111765F || sigma_schedule(37)[12] != 0.667F ||
        sigma_schedule(41)[13] != 0.675325F)
        throw std::runtime_error("Interior FlowMatch Euler sigma differs from NumPy");
    if (round_bf16(1.00390625F) != 1.0F || round_bf16(1.01171875F) != 1.015625F)
        throw std::runtime_error("BF16 conversion does not round ties to even");
    if (!std::isnan(round_bf16(std::numeric_limits<float>::quiet_NaN())))
        throw std::runtime_error("BF16 conversion erased a nonfinite input");
    if (next_latent(-65536.0F, 66048.0F, 1.0F, 0.0F) != 512.0F)
        throw std::runtime_error("Euler update lost a finite post-cancellation value");
    if (guided_velocity(2.0F, 1.0F, 4.0F) != 5.0F)
        throw std::runtime_error("Classifier-free guidance mixed the wrong scores");
}
