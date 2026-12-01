/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/ltx2/runtime/rng.h"

#include <cmath>
#include <stdexcept>

int main() {
    if (trtmc::ltx2::sampling_seed(0) != 0 ||
        trtmc::ltx2::sampling_seed(4294967295LL) != 4294967295U)
        throw std::runtime_error("LTX-2 valid seed boundary rejected");
    for (const auto seed : {-1LL, 4294967296LL}) {
        bool rejected = false;
        try {
            trtmc::ltx2::sampling_seed(seed);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        if (!rejected)
            throw std::runtime_error("LTX-2 sampling seed was truncated");
    }
    // Recorded from NumPy RandomState(42).standard_normal(12), float64.
    const double expected[] = {0.4967141530112327, -0.13826430117118466, 0.6476885381006925,
                               1.5230298564080254, -0.23415337472333597, -0.23413695694918055,
                               1.5792128155073915, 0.7674347291529088,   -0.4694743859349521,
                               0.5425600435859647, -0.46341769281246226, -0.46572975357025687};
    trtmc::ltx2::NormalGenerator random(42);
    for (const auto value : expected)
        if (!(std::abs(random.normal() - value) <= 2e-15))
            throw std::runtime_error("LTX-2 RandomState Gaussian compatibility regression");
    trtmc::ltx2::NormalGenerator first(42), second(42);
    for (int i = 0; i < 101; ++i)
        if (first.normal() != second.normal())
            throw std::runtime_error("LTX-2 independent seeded generators diverged");
    trtmc::ltx2::NormalGenerator zero(0);
    if (!(std::abs(zero.normal() - 1.764052345967664) <= 2e-15) ||
        !(std::abs(zero.normal() - 0.4001572083672233) <= 2e-15))
        throw std::runtime_error("LTX-2 RandomState cached Gaussian regression");
}
