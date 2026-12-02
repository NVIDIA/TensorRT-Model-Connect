/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/marigold/runtime/sampling.h"

#include <cmath>
#include <stdexcept>

int main() {
    using trtmc::marigold::ddim_coefficients;
    using trtmc::marigold::ddim_update;
    // At zero SNR the clean sample is -velocity. Recover epsilon without dividing by alpha.
    if (!(std::abs(ddim_update(3.0F, 2.0F, ddim_coefficients(0.0, 0.36)) - 1.2F) < 1e-6F))
        throw std::runtime_error("incorrect velocity update at zero SNR");
    // This cancellation preserves 2^(-15). Rounding intermediates to FP16 gives zero.
    constexpr float small = 0.000030517578125F;
    if (!(std::abs(ddim_update(1.0F + small, 1.0F, ddim_coefficients(0.0, 0.5)) -
                   small * std::sqrt(0.5F)) < 1e-9F))
        throw std::runtime_error("velocity update rounded away a small residual");
}
