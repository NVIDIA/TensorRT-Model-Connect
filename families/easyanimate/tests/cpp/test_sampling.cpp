/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/easyanimate/runtime/sampling.h"
int main() {
    const float expected[]{1.364992297F, -.3965239753F, .0044985262F, -.5806130553F};
    auto actual = trtmc::easyanimate::initial_noise(7, 4);
    auto other_seed = trtmc::easyanimate::initial_noise(8, 4);
    if (actual.size() != 4 || other_seed.size() != 4)
        return 1;
    for (size_t i = 0; i < 4; ++i)
        if (!(std::abs(actual[i] - expected[i]) <= 2e-7F) || !std::isfinite(other_seed[i]))
            return 1;
    if (other_seed == actual)
        return 1;
    return 0;
}
