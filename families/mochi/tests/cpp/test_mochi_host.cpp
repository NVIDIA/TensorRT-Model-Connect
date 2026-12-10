/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/mochi/runtime/scheduler.h"

#include <cmath>
#include <iostream>
#include <stdexcept>

int main() {
    using namespace trtmc::mochi;
    const auto sigma = flow_sigmas(4);
    if (sigma.size() != 5 || sigma.front() != 0.0F || sigma.back() != 1.0F ||
        std::abs(sigma[1] - 0.0125F) > 1e-7F || std::abs(sigma[3] - 0.275F) > 1e-7F) {
        std::cerr << "unexpected Mochi flow schedule\n";
        return 1;
    }
    if (bf16_round(1.00390625F) != 1.0F || bf16_round(1.01171875F) != 1.015625F) {
        std::cerr << "BF16 half-way values must round to even\n";
        return 1;
    }
    // The negative control rounds the guidance product before adding to the base (7.6 -> 7.59375).
    // The FP32 path crosses a rounding midpoint that per-operation BF16 arithmetic loses.
    constexpr float conditional = -5.0F, unconditional = -6.0F, scale = 7.6F;
    const float guided = guided_prediction(conditional, unconditional, scale);
    if (bf16_round(guided) != 1.6015625F ||
        bf16_round(guided) == bf16_round(unconditional + bf16_round(scale))) {
        std::cerr << "guidance rounded before the Euler step\n";
        return 1;
    }
    try {
        (void)flow_sigmas(1);
        return 1;
    } catch (const std::invalid_argument&) {
        return 0;
    }
}
